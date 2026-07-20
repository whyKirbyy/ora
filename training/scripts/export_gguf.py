#!/usr/bin/env python3
"""Export fine-tuned Ora model to GGUF for Ollama deployment.

Pipeline:
1. Fuse LoRA adapters with base model (mlx_lm.fuse)
2. Convert fused model to GGUF (mlx_lm.fuse --export-gguf OR llama.cpp)
3. Create Ollama Modelfile
4. Import into Ollama with `ollama create`

Usage:
    # Activate the venv first:
    source training/.venv/bin/activate

    # Full pipeline (fuse + GGUF + Ollama import):
    python scripts/export_gguf.py

    # Fuse only (no GGUF export):
    python scripts/export_gguf.py --fuse-only

    # Skip Ollama import:
    python scripts/export_gguf.py --no-ollama

    # Custom model name:
    python scripts/export_gguf.py --model-name ora-v1

    # Dry-run:
    python scripts/export_gguf.py --dry-run

Requirements:
    pip install "mlx-lm[train]"
    ollama (for import step)
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml is required. Install with: pip install pyyaml")
    sys.exit(1)


SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
LORA_CONFIG = SCRIPT_DIR / "lora_config.yaml"


def load_lora_config() -> dict:
    """Load the LoRA config YAML."""
    if not LORA_CONFIG.exists():
        print(f"ERROR: LoRA config not found: {LORA_CONFIG}")
        sys.exit(1)
    with open(LORA_CONFIG, "r") as f:
        return yaml.safe_load(f)


def resolve_adapter_path(config: dict) -> Path:
    """Resolve the adapter path."""
    adapter_rel = config.get("adapter_path", "../adapters")
    return (SCRIPT_DIR / adapter_rel).resolve()


def get_fp16_model_name(config: dict) -> str:
    """Get the FP16 (non-quantized) version of the base model.

    C9 fix: We must fuse LoRA into the FP16 base model, NOT the 4-bit
    quantized one. Fusing into 4-bit and then re-quantizing to GGUF
    causes double quantization loss.

    The 4-bit model is only used for training (QLoRA). For export,
    we need the original FP16 weights + LoRA deltas merged at full
    precision, then quantize once to GGUF.
    """
    model = config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")

    # Map known 4-bit MLX models to their FP16 HuggingFace counterparts
    fp16_map = {
        "mlx-community/Qwen2.5-3B-Instruct-4bit": "Qwen/Qwen2.5-3B-Instruct",
        "mlx-community/Qwen2.5-3B-Instruct-8bit": "Qwen/Qwen2.5-3B-Instruct",
    }

    if model in fp16_map:
        return fp16_map[model]

    # If already FP16 or unknown, use as-is
    if "4bit" not in model and "8bit" not in model:
        return model

    # Generic fallback: strip quantization suffix
    for suffix in ["-4bit", "-8bit", "-bf16"]:
        if model.endswith(suffix):
            base = model[:-len(suffix)]
            # Convert mlx-community namespace to original
            if base.startswith("mlx-community/"):
                base = base.replace("mlx-community/", "")
                # Try Qwen namespace
                if base.startswith("Qwen"):
                    return f"Qwen/{base}"
            return base

    return model


def fuse_model(config: dict, fused_dir: Path, dry_run: bool = False) -> bool:
    """Fuse LoRA adapters with the base model and dequantize to FP16.

    C9 fix: Uses --dequantize to produce FP16 output from the already-cached
    4-bit model. This avoids double quantization (4-bit → Q4_K_M) by
    dequantizing during fusion, so Ollama/llama.cpp quantizes from FP16.
    No separate FP16 download needed.
    """
    model = config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")
    adapter_path = resolve_adapter_path(config)

    print(f"\n1. Fusing adapters with base model...")
    print(f"   Base model:    {model} (already cached)")
    print(f"   Dequantize:    Yes (C9 fix — output will be FP16)")
    print(f"   Adapter path:  {adapter_path}")
    print(f"   Fused output:  {fused_dir}")

    # Check adapter exists
    adapter_file = adapter_path / "adapters.safetensors"
    if not adapter_file.exists():
        print(f"   ERROR: Adapter not found: {adapter_file}")
        print(f"   Run fine_tune.py first!")
        return False

    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model,
        "--adapter-path", str(adapter_path),
        "--save-path", str(fused_dir),
        "--dequantize",  # C9: output FP16, avoids double quantization
    ]

    if dry_run:
        print(f"   [DRY RUN] Would execute: {' '.join(cmd)}")
        return True

    try:
        subprocess.run(cmd, check=True)
        print(f"   Fused model saved to: {fused_dir}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ERROR: Fusing failed with exit code {e.returncode}")
        return False


def is_supported_for_mlx_gguf_export(model_name: str) -> bool:
    """Check if the model architecture is supported by mlx_lm.fuse --export-gguf.

    As of mlx-lm v0.31.1, only llama, mistral, and mixtral architectures
    are supported for GGUF export. Qwen2 is NOT supported.
    """
    supported_keywords = ["llama", "mistral", "mixtral"]
    model_lower = model_name.lower()
    return any(kw in model_lower for kw in supported_keywords)


def export_gguf(config: dict, fused_dir: Path, gguf_path: Path,
                dry_run: bool = False) -> bool:
    """Export fused model to GGUF format.

    For Qwen2 models: uses llama.cpp or Ollama's built-in converter
    (mlx_lm.fuse --export-gguf does NOT support Qwen2 architecture).

    For llama/mistral/mixtral: uses mlx_lm.fuse --export-gguf directly.
    """
    model = config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")
    adapter_path = resolve_adapter_path(config)

    print(f"\n2. Exporting to GGUF...")
    print(f"   Output: {gguf_path}")

    # Check if mlx-lm's built-in GGUF export supports this architecture
    if not is_supported_for_mlx_gguf_export(model):
        print(f"   NOTE: mlx_lm.fuse --export-gguf does not support Qwen2.")
        print(f"   Using llama.cpp / Ollama converter instead.")
        return export_gguf_llama_cpp(fused_dir, gguf_path, dry_run)

    # For supported architectures: use mlx_lm.fuse --export-gguf
    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model,
        "--adapter-path", str(adapter_path),
        "--export-gguf",
        "--gguf-path", str(gguf_path),
    ]

    if dry_run:
        print(f"   [DRY RUN] Would execute: {' '.join(cmd)}")
        return True

    try:
        subprocess.run(cmd, check=True)
        if gguf_path.exists():
            size_mb = gguf_path.stat().st_size / (1024 * 1024)
            print(f"   GGUF exported: {gguf_path} ({size_mb:.0f} MB)")
            return True
        else:
            print(f"   WARNING: GGUF file not created at expected path")
            return False
    except subprocess.CalledProcessError as e:
        print(f"   WARNING: mlx_lm.fuse --export-gguf failed (exit {e.returncode})")
        print(f"   Trying alternative: llama.cpp conversion...")
        return export_gguf_llama_cpp(fused_dir, gguf_path, dry_run)


def export_gguf_llama_cpp(fused_dir: Path, gguf_path: Path,
                          dry_run: bool = False) -> bool:
    """Alternative: Convert to GGUF using llama.cpp's convert script.

    Requires llama.cpp to be installed. This is a fallback if mlx_lm.fuse
    --export-gguf doesn't support the model architecture.
    """
    # Check if llama.cpp convert script is available
    llama_convert = shutil.which("convert_hf_to_gguf.py")
    llama_quantize = shutil.which("llama-quantize")

    if not llama_convert:
        # Check common install locations
        possible_paths = [
            Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
            Path("/usr/local/bin/convert_hf_to_gguf.py"),
        ]
        for p in possible_paths:
            if p.exists():
                llama_convert = str(p)
                break

    if not llama_convert:
        print("   ERROR: llama.cpp not found. Install it:")
        print("     brew install llama.cpp")
        print("   Or clone: git clone https://github.com/ggerganov/llama.cpp")
        print()
        print("   Alternative: use Ollama's built-in converter:")
        print(f"     ollama create ora -f Modelfile --quantize q4_K_M")
        print(f"   (with a Modelfile pointing to the fused HF model directory)")
        return False

    # Step 1: Convert fused model to FP16 GGUF
    fp16_gguf = gguf_path.parent / "model-fp16.gguf"
    cmd_convert = [
        sys.executable, str(llama_convert),
        str(fused_dir),
        "--outfile", str(fp16_gguf),
        "--outtype", "f16",
    ]

    if dry_run:
        print(f"   [DRY RUN] Would execute: {' '.join(cmd_convert)}")
        return True

    try:
        subprocess.run(cmd_convert, check=True)
    except subprocess.CalledProcessError:
        print("   ERROR: llama.cpp convert failed")
        return False

    # Step 2: Quantize to Q4_K_M
    if not llama_quantize:
        llama_quantize_path = Path.home() / "llama.cpp" / "build" / "bin" / "llama-quantize"
        if llama_quantize_path.exists():
            llama_quantize = str(llama_quantize_path)

    if llama_quantize:
        cmd_quantize = [
            str(llama_quantize),
            str(fp16_gguf),
            str(gguf_path),
            "Q4_K_M",
        ]
        try:
            subprocess.run(cmd_quantize, check=True)
            # Remove FP16 intermediate
            fp16_gguf.unlink(missing_ok=True)
            return True
        except subprocess.CalledProcessError:
            print("   ERROR: llama.cpp quantize failed")
            return False
    else:
        print(f"   WARNING: llama-quantize not found. FP16 GGUF saved at: {fp16_gguf}")
        print(f"   Quantize manually: llama-quantize {fp16_gguf} {gguf_path} Q4_K_M")
        return True  # FP16 is still usable


def create_modelfile(gguf_path: Path, modelfile_path: Path, fused_dir: Path,
                     dry_run: bool = False) -> bool:
    """Create an Ollama Modelfile for the fine-tuned model."""
    print(f"\n3. Creating Ollama Modelfile...")

    # Determine the source: GGUF file or fused HF directory
    if gguf_path.exists():
        from_path = str(gguf_path)
    else:
        # Fallback: point to fused HF directory (Ollama can convert)
        from_path = str(fused_dir)

    # C10 fix: Include ChatML TEMPLATE directive so Ollama formats
    # prompts correctly. Without this, Ollama uses a default template
    # that doesn't match what the model was trained on (ChatML).
    modelfile_content = f"""# Ora - Fine-tuned Qwen 2.5 3B for voice assistant
# Generated by export_gguf.py

FROM {from_path}

# ChatML template matching Qwen2.5-Instruct training format
TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
\"\"\"

# Inference parameters matching Ora's backend config
PARAMETER num_ctx 2048
PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
"""

    if dry_run:
        print(f"   [DRY RUN] Would write Modelfile to: {modelfile_path}")
        print(f"   FROM {from_path}")
        return True

    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    print(f"   Modelfile saved: {modelfile_path}")
    return True


def ollama_create(model_name: str, modelfile_path: Path,
                  quantize: str = "q4_K_M",
                  dry_run: bool = False) -> bool:
    """Import the model into Ollama.

    When the Modelfile FROM points to a safetensors directory (not a GGUF
    file), Ollama can convert and quantize it directly using
    --quantize q4_K_M. This requires no external tools (llama.cpp).
    """
    print(f"\n4. Importing into Ollama as '{model_name}'...")

    ollama = shutil.which("ollama")
    if not ollama:
        print("   WARNING: Ollama not found in PATH")
        print(f"   Import manually: ollama create {model_name} -f {modelfile_path}")
        return False

    cmd = [ollama, "create", model_name, "-f", str(modelfile_path)]

    # Check if Modelfile FROM points to a safetensors directory (not GGUF)
    # In that case, we need --quantize for Ollama to do the conversion
    if modelfile_path.exists():
        content = modelfile_path.read_text()
        from_line = [l for l in content.splitlines() if l.strip().startswith("FROM")]
        if from_line:
            from_path = from_line[0].split("FROM", 1)[1].strip()
            if not from_path.endswith(".gguf"):
                cmd.extend(["--quantize", quantize])
                print(f"   Using Ollama built-in conversion (quantize={quantize})")

    if dry_run:
        print(f"   [DRY RUN] Would execute: {' '.join(cmd)}")
        return True

    try:
        subprocess.run(cmd, check=True)
        print(f"   Model imported as: {model_name}")
        print(f"\n   Test it with:")
        print(f"     ollama run {model_name} 'turn on the living room lights'")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ERROR: Ollama create failed (exit {e.returncode})")
        print(f"   Try manually: ollama create {model_name} -f {modelfile_path}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Export fine-tuned Ora model to GGUF for Ollama"
    )
    parser.add_argument(
        "--model-name", type=str, default="ora",
        help="Ollama model name (default: ora)"
    )
    parser.add_argument(
        "--fuse-only", action="store_true",
        help="Only fuse adapters, skip GGUF export and Ollama import"
    )
    parser.add_argument(
        "--no-ollama", action="store_true",
        help="Skip Ollama import step"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for fused model and GGUF (default: training/export/)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing"
    )

    args = parser.parse_args()

    config = load_lora_config()

    # Set up output paths
    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = TRAINING_DIR / "export"

    fused_dir = output_dir / "fused_model"
    gguf_path = output_dir / f"{args.model_name}-q4_k_m.gguf"
    modelfile_path = output_dir / "Modelfile"

    print("=" * 60)
    print("Ora Model Export Pipeline")
    print("=" * 60)
    print(f"  Base model:    {config.get('model', 'N/A')} (cached)")
    print(f"  Dequantize:    Yes (fuse outputs FP16)")
    print(f"  Adapter:       {resolve_adapter_path(config)}")
    print(f"  Output dir:    {output_dir}")
    print(f"  GGUF path:     {gguf_path}")
    print(f"  Ollama name:   {args.model_name}")
    print("=" * 60)

    # Step 1: Fuse
    if not fuse_model(config, fused_dir, args.dry_run):
        sys.exit(1)

    if args.fuse_only:
        print("\n--fuse-only specified, stopping here.")
        return

    # Step 2: Try GGUF export (optional — Ollama can convert from safetensors)
    gguf_ok = export_gguf(config, fused_dir, gguf_path, args.dry_run)

    if not gguf_ok:
        print("\n   GGUF export skipped (llama.cpp not available).")
        print("   Ollama will convert from safetensors directly.")

    # Step 3: Create Modelfile (FROM = GGUF if available, else fused dir)
    create_modelfile(gguf_path, modelfile_path, fused_dir, args.dry_run)

    # Step 4: Import into Ollama
    if not args.no_ollama:
        ollama_create(args.model_name, modelfile_path, dry_run=args.dry_run)

    print("\n" + "=" * 60)
    print("Export pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExport interrupted by user.")
        print("Partial files may remain in the export directory.")
        sys.exit(130)

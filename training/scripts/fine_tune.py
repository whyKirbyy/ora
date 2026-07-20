#!/usr/bin/env python3
"""Fine-tune Qwen 2.5 3B Instruct for Ora using MLX-LM QLoRA.

This script wraps mlx_lm.lora with Ora-specific configuration:
- Loads the LoRA config from lora_config.yaml
- Validates that training data exists
- Applies NEFTune (Noisy Embedding Fine-Tuning) patch for regularization
- Runs fine-tuning with prompt masking (train on completions only)
- Optionally evaluates on the validation set after training

Usage:
    # Activate the venv first:
    source training/.venv/bin/activate

    # Fine-tune (from the training/ directory):
    python scripts/fine_tune.py

    # Fine-tune with custom iterations:
    python scripts/fine_tune.py --iters 300

    # Resume from a checkpoint:
    python scripts/fine_tune.py --resume

    # Evaluate only (no training):
    python scripts/fine_tune.py --eval-only

    # Dry-run (validate config without training):
    python scripts/fine_tune.py --dry-run

    # Disable NEFTune:
    python scripts/fine_tune.py --no-neftune

Requirements:
    pip install "mlx-lm[train]"
"""

import argparse
import io
import json
import os
import re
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


def resolve_data_path(config: dict) -> Path:
    """Resolve the data path relative to the script directory."""
    data_rel = config.get("data", "../final/mlx")
    # The data path in the config is relative to where mlx_lm.lora runs from,
    # which is the scripts/ directory. Resolve it.
    return (SCRIPT_DIR / data_rel).resolve()


def resolve_adapter_path(config: dict) -> Path:
    """Resolve the adapter output path."""
    adapter_rel = config.get("adapter_path", "../adapters")
    return (SCRIPT_DIR / adapter_rel).resolve()


class TeeStream:
    """Write to both the original stream and a StringIO buffer.

    Used to capture mlx-lm's training output (val loss lines, etc.)
    while still printing it live to the terminal.
    """

    def __init__(self, original: io.TextIOBase):
        self.original = original
        self.buffer = io.StringIO()

    def write(self, data: str) -> int:
        self.original.write(data)
        self.buffer.write(data)
        return len(data)

    def flush(self):
        self.original.flush()

    def getvalue(self) -> str:
        return self.buffer.getvalue()

    # Delegate attributes like fileno(), isatty(), etc. to the original
    # stream so that libraries checking sys.stdout properties don't break.
    def __getattr__(self, name: str):
        return getattr(self.original, name)


# Regex for mlx-lm's val loss output line:
#   "Iter 50: Val loss 1.234, Val took 5.678s"
_VAL_LOSS_RE = re.compile(
    r"Iter\s+(\d+):\s+Val loss\s+([\d.]+)"
)


def parse_val_losses(log_text: str) -> list[tuple[int, float]]:
    """Extract (iteration, val_loss) pairs from training log text.

    Returns a list of (iter, loss) tuples sorted by iteration.
    """
    results = []
    for m in _VAL_LOSS_RE.finditer(log_text):
        it = int(m.group(1))
        loss = float(m.group(2))
        results.append((it, loss))
    return sorted(results, key=lambda x: x[0])


def select_best_checkpoint(
    adapter_path: Path,
    val_losses: list[tuple[int, float]],
    save_every: int = 50,
) -> dict | None:
    """Select the checkpoint with lowest val loss and install it as the active adapter.

    Args:
        adapter_path: Directory containing checkpoint files.
        val_losses: List of (iteration, val_loss) tuples from training.
        save_every: Checkpoint save interval (to map iterations to files).

    Returns:
        A dict with selection results, or None if no valid checkpoints found.
    """
    if not val_losses:
        print("[checkpoint-select] No val loss data found — skipping.")
        return None

    # Map iterations to checkpoint filenames.
    # Checkpoints are saved at multiples of save_every as "{iter:07d}_adapters.safetensors".
    # The final checkpoint is always "adapters.safetensors".
    # Val loss is also evaluated at iter 1 (pre-training) and iter == iters (final),
    # but only multiples of save_every have checkpoint files.
    max_iter = max(it for it, _ in val_losses)

    # Filter to iterations that have checkpoint files
    selectable = []
    for it, loss in val_losses:
        if it == max_iter:
            # Final iter → adapters.safetensors (always exists)
            ckpt_file = adapter_path / "adapters.safetensors"
        elif it % save_every == 0:
            ckpt_file = adapter_path / f"{it:07d}_adapters.safetensors"
        else:
            # No checkpoint file for this eval point (e.g., iter 1)
            continue

        if ckpt_file.exists():
            selectable.append((it, loss, ckpt_file))

    if not selectable:
        print("[checkpoint-select] No checkpoint files found — skipping.")
        return None

    # Find best (lowest val loss)
    best_it, best_loss, best_file = min(selectable, key=lambda x: x[1])
    final_it, final_loss, final_file = selectable[-1]  # Last = final iter

    active_adapter = adapter_path / "adapters.safetensors"

    # Print summary table
    print()
    print("=" * 60)
    print("Checkpoint Selection (best val loss)")
    print("=" * 60)
    for it, loss, ckpt in selectable:
        marker = " <-- best" if it == best_it else ""
        print(f"  Iter {it:>6d}: val_loss={loss:.3f}  [{ckpt.name}]{marker}")
    print("-" * 60)

    if best_it == final_it:
        print(f"Final checkpoint IS the best (iter {best_it}, val_loss={best_loss:.3f}).")
        print("No action needed.")
    else:
        print(
            f"Selected checkpoint at iter {best_it} with val_loss={best_loss:.3f} "
            f"(final was iter {final_it} val_loss={final_loss:.3f})"
        )
        # Back up final adapter, then copy best over it
        backup = adapter_path / "adapters_final.safetensors"
        shutil.copy2(active_adapter, backup)
        shutil.copy2(best_file, active_adapter)
        print(f"  Backed up final to: {backup.name}")
        print(f"  Copied {best_file.name} → {active_adapter.name}")

    print("=" * 60)

    # Save results to JSON
    result = {
        "best_iter": best_it,
        "best_val_loss": best_loss,
        "final_iter": final_it,
        "final_val_loss": final_loss,
        "selected_file": best_file.name,
        "all_checkpoints": [
            {"iter": it, "val_loss": loss, "file": ckpt.name}
            for it, loss, ckpt in selectable
        ],
    }
    result_path = adapter_path / "checkpoint_selection.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to: {result_path}")

    return result


def validate_data(data_path: Path) -> bool:
    """Validate that required training data files exist."""
    train_file = data_path / "train.jsonl"
    valid_file = data_path / "valid.jsonl"

    ok = True
    if not train_file.exists():
        print(f"ERROR: Training data not found: {train_file}")
        ok = False
    else:
        # Count examples
        with open(train_file) as f:
            n_train = sum(1 for line in f if line.strip())
        print(f"  train.jsonl: {n_train} examples")

    if not valid_file.exists():
        print(f"WARNING: Validation data not found: {valid_file}")
        print("  Training will proceed without validation reporting")
    else:
        with open(valid_file) as f:
            n_val = sum(1 for line in f if line.strip())
        print(f"  valid.jsonl: {n_val} examples")

    # Validate format of first example
    if train_file.exists():
        with open(train_file) as f:
            first_line = f.readline().strip()
            try:
                example = json.loads(first_line)
                if "messages" not in example:
                    print("ERROR: Training data is not in mlx-lm chat format")
                    print("  Expected: {\"messages\": [{\"role\": ..., \"content\": ...}]}")
                    print(f"  Got keys: {list(example.keys())}")
                    ok = False
                else:
                    roles = [m["role"] for m in example["messages"]]
                    print(f"  Format: mlx-lm chat (roles: {roles})")
            except (json.JSONDecodeError, KeyError) as e:
                print(f"ERROR: Invalid training data format: {e}")
                ok = False

    return ok


def build_command(config: dict, args: argparse.Namespace) -> list:
    """Build the mlx_lm.lora command from config and CLI args."""
    data_path = resolve_data_path(config)
    adapter_path = resolve_adapter_path(config)

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--config", str(LORA_CONFIG),
        # Override paths to be absolute (since CWD may vary)
        "--data", str(data_path),
        "--adapter-path", str(adapter_path),
    ]

    # Training mode
    if args.eval_only:
        cmd.append("--test")
        # For eval, we don't train
        # Remove --train if it would be added by config
    else:
        cmd.append("--train")
        cmd.append("--mask-prompt")  # Train on completions only

    # CLI overrides
    if args.iters is not None:
        cmd.extend(["--iters", str(args.iters)])

    if args.batch_size is not None:
        cmd.extend(["--batch-size", str(args.batch_size)])

    if args.lr is not None:
        cmd.extend(["--learning-rate", str(args.lr)])

    if args.resume:
        adapter_file = adapter_path / "adapters.safetensors"
        if adapter_file.exists():
            cmd.extend(["--resume-adapter-file", str(adapter_file)])
            print(f"  Resuming from: {adapter_file}")
        else:
            print(f"WARNING: No adapter found at {adapter_file}, starting fresh")

    if args.grad_checkpoint:
        cmd.append("--grad-checkpoint")

    return cmd


def print_config_summary(config: dict, args: argparse.Namespace):
    """Print a summary of the training configuration."""
    data_path = resolve_data_path(config)
    adapter_path = resolve_adapter_path(config)
    lora = config.get("lora_parameters", {})

    print("=" * 60)
    print("Ora Fine-Tuning Configuration (MLX-LM QLoRA)")
    print("=" * 60)
    print(f"  Model:          {config.get('model', 'N/A')}")
    print(f"  Fine-tune type: {config.get('fine_tune_type', 'lora')}")
    print(f"  Data:           {data_path}")
    print(f"  Adapter output: {adapter_path}")
    print()
    print(f"  LoRA rank:      {lora.get('rank', 'N/A')}")
    print(f"  LoRA scale:     {lora.get('scale', 'N/A')} (alpha/rank)")
    print(f"  LoRA dropout:   {lora.get('dropout', 'N/A')}")
    print(f"  LoRA keys:      {len(lora.get('keys', []))} layers")
    print(f"  Num layers:     {config.get('num_layers', 'N/A')}")
    print()
    iters = args.iters if args.iters is not None else config.get("iters", "N/A")
    batch = args.batch_size if args.batch_size is not None else config.get("batch_size", "N/A")
    lr = args.lr if args.lr is not None else config.get("learning_rate", "N/A")
    print(f"  Iterations:     {iters}")
    print(f"  Batch size:     {batch}")
    print(f"  Grad accum:     {config.get('grad_accumulation_steps', 1)}")
    eff_batch = (args.batch_size or config.get("batch_size", 4)) * config.get("grad_accumulation_steps", 1)
    print(f"  Effective batch: {eff_batch}")
    print(f"  Learning rate:  {lr}")
    print(f"  Max seq length: {config.get('max_seq_length', 'N/A')}")
    print(f"  Seed:           {config.get('seed', 'N/A')}")
    print()
    print(f"  Mask prompt:    True (train on completions only)")
    print(f"  Save every:     {config.get('save_every', 'N/A')} steps")
    print(f"  Eval every:     {config.get('steps_per_eval', 'N/A')} steps")
    print(f"  Grad checkpoint: {args.grad_checkpoint or config.get('grad_checkpoint', False)}")

    lr_sched = config.get("lr_schedule", {})
    if lr_sched:
        print(f"  LR schedule:    {lr_sched.get('name', 'N/A')}")
        print(f"  LR warmup:      {lr_sched.get('warmup', 'N/A')} steps")

    neftune_status = "disabled" if args.no_neftune else f"alpha={args.neftune_alpha}"
    print(f"  NEFTune:        {neftune_status}")

    print("=" * 60)


def run_training_in_process(config: dict, args: argparse.Namespace):
    """Run fine-tuning in-process to support NEFTune monkey-patching.

    This uses mlx_lm.lora's internal API instead of subprocess so that
    the NEFTune patch (which replaces trainer.default_loss) takes effect
    in the same Python process.

    CRITICAL: We replicate mlx_lm.lora's main() config-merging logic here.
    build_parser().parse_args() alone leaves most args as None (store_true
    defaults to None, not False). The YAML config and CONFIG_DEFAULTS must
    be merged in the same order as main():
      1. Parse CLI args
      2. Load YAML config, fill in None values from config
      3. Fill remaining None values from CONFIG_DEFAULTS
      4. Convert to SimpleNamespace for run()
    Without this, np.random.seed(None) crashes and all config values are lost.
    """
    import types as _types

    import yaml as _yaml
    from mlx_lm.lora import (
        CONFIG_DEFAULTS as LORA_CONFIG_DEFAULTS,
        build_parser,
        run as lora_run,
        yaml_loader,
    )

    # Build the mlx_lm.lora argument list
    data_path = resolve_data_path(config)
    adapter_path = resolve_adapter_path(config)

    argv = [
        "--config", str(LORA_CONFIG),
        "--data", str(data_path),
        "--adapter-path", str(adapter_path),
    ]

    if args.eval_only:
        argv.append("--test")
    else:
        argv.append("--train")
        argv.append("--mask-prompt")

    if args.iters is not None:
        argv.extend(["--iters", str(args.iters)])

    if args.batch_size is not None:
        argv.extend(["--batch-size", str(args.batch_size)])

    if args.lr is not None:
        argv.extend(["--learning-rate", str(args.lr)])

    if args.resume:
        adapter_file = adapter_path / "adapters.safetensors"
        if adapter_file.exists():
            argv.extend(["--resume-adapter-file", str(adapter_file)])
            print(f"  Resuming from: {adapter_file}")
        else:
            print(f"WARNING: No adapter found at {adapter_file}, starting fresh")

    if args.grad_checkpoint:
        argv.append("--grad-checkpoint")

    # Apply NEFTune patch BEFORE running training
    neftune_alpha = args.neftune_alpha
    if not args.no_neftune and not args.eval_only and neftune_alpha > 0:
        # W7 fix: ensure scripts/ is on sys.path for the neftune_patch import
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        from neftune_patch import patch_training
        patch_training(alpha=neftune_alpha)
    elif args.no_neftune:
        print("[NEFTune] Disabled by --no-neftune flag")

    # Memory management: hard cap to prevent OOM crashes.
    # DoRA + mx.compile causes 3.2x memory amplification (17.2 GB vs 5.4 GB)
    # because the compiled Metal shader pre-allocates ALL dequantized weight
    # matrices simultaneously. We set three limits as a safety net:
    #   1. wired_limit: OS-level GPU memory reservation (90% of recommended)
    #   2. memory_limit: MLX allocator hard cap (75% of total RAM)
    #   3. cache_limit: Metal buffer pool cap (2 GB — reduced from 4 GB)
    try:
        import mlx.core as mx

        # Wired limit: controls how much unified memory the Metal driver can wire.
        # Setting this prevents the GPU from consuming all system memory and
        # triggering kIOGPUCommandBufferCallbackErrorOutOfMemory.
        device_info = mx.device_info()
        wired_limit = int(device_info["max_recommended_working_set_size"] * 0.9)
        mx.set_wired_limit(wired_limit)
        print(f"[MLX] Wired limit: {wired_limit / (1024**3):.1f} GB "
              f"(90% of {device_info['max_recommended_working_set_size'] / (1024**3):.1f} GB recommended)")

        # Memory limit: MLX allocator hard cap
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        memory_limit = int(total_bytes * 0.75)  # 75% = 13.5 GB on 18 GB system
        prev_limit = mx.set_memory_limit(memory_limit)
        print(f"[MLX] Memory limit: {memory_limit / (1024**3):.1f} GB "
              f"(75% of {total_bytes / (1024**3):.0f} GB, was {prev_limit / (1024**3):.1f} GB)")

        # Cache limit: 2 GB. Reduced from 4 GB. DoRA's repeated dequantize calls
        # generate many transient buffers that fill the cache. A smaller cache
        # forces earlier reclamation. 0 disables caching (30-50% perf hit).
        cache_limit_bytes = 2 * 1024 ** 3  # 2 GB
        mx.set_cache_limit(cache_limit_bytes)
        print(f"[MLX] Cache limit: {cache_limit_bytes / (1024**3):.0f} GB")
    except Exception as e:
        print(f"[MLX] Warning: Could not set memory limits: {e}")

    # C1 fix: Replicate mlx_lm.lora main()'s config-merging logic.
    # Step 1: Parse CLI args through mlx_lm's parser
    lora_parser = build_parser()
    parsed = lora_parser.parse_args(argv)
    config_file = parsed.config
    lora_args = vars(parsed)

    # Step 2: Load YAML config, fill in None values from config file
    if config_file:
        print(f"  Loading LoRA config: {config_file}")
        with open(config_file, "r") as f:
            yaml_config = _yaml.load(f, yaml_loader)
        for k, v in yaml_config.items():
            if lora_args.get(k, None) is None:
                lora_args[k] = v

    # Step 3: Fill remaining None values from CONFIG_DEFAULTS
    for k, v in LORA_CONFIG_DEFAULTS.items():
        if lora_args.get(k, None) is None:
            lora_args[k] = v

    # Step 4: Convert to SimpleNamespace (what run() expects)
    lora_ns = _types.SimpleNamespace(**lora_args)

    # Create adapter output directory
    adapter_path.mkdir(parents=True, exist_ok=True)

    # Run
    mode = "Evaluating" if args.eval_only else "Fine-tuning"
    print(f"\n{mode} (in-process)...")
    print(f"  argv: {' '.join(argv)}")
    print("-" * 60)

    import os as _os
    _os.environ["TOKENIZERS_PARALLELISM"] = "true"

    # Capture stdout to parse val losses after training completes,
    # while still printing everything live to the terminal.
    tee = TeeStream(sys.stdout)
    original_stdout = sys.stdout
    sys.stdout = tee
    try:
        lora_run(lora_ns)
    finally:
        sys.stdout = original_stdout
    captured_output = tee.getvalue()

    print("-" * 60)
    print(f"\n{mode} completed successfully!")

    if not args.eval_only:
        print(f"Adapter saved to: {adapter_path}")

        # Save the full training log for later analysis / standalone selection
        log_path = adapter_path / "training.log"
        with open(log_path, "w") as f:
            f.write(captured_output)
        print(f"Training log saved to: {log_path}")

        # Post-training: select best checkpoint by validation loss
        save_every = config.get("save_every", 50)
        val_losses = parse_val_losses(captured_output)
        if val_losses:
            select_best_checkpoint(adapter_path, val_losses, save_every=save_every)
        else:
            print("[checkpoint-select] No val loss lines found in training output.")
            print("  (This may happen if validation data was missing.)")

        print(f"\nNext steps:")
        print(f"  1. Run: python scripts/export_gguf.py")
        print(f"  2. Import into Ollama for testing")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen 2.5 3B for Ora using MLX-LM QLoRA"
    )
    parser.add_argument(
        "--iters", type=int, default=None,
        help="Override number of training iterations"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="Override learning rate"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from existing adapter checkpoint"
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Evaluate on test set only (no training)"
    )
    parser.add_argument(
        "--grad-checkpoint", action="store_true",
        help="Enable gradient checkpointing (saves memory, slower)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print config and validate without running"
    )
    parser.add_argument(
        "--no-neftune", action="store_true",
        help="Disable NEFTune noise injection"
    )
    parser.add_argument(
        "--neftune-alpha", type=float, default=5.0,
        help="NEFTune noise magnitude (default: 5.0)"
    )

    args = parser.parse_args()

    # Load config
    config = load_lora_config()

    # Print configuration
    print_config_summary(config, args)

    # Validate data
    print("\nValidating training data...")
    data_path = resolve_data_path(config)
    if not validate_data(data_path):
        print("\nERROR: Data validation failed. Run prepare.py first.")
        sys.exit(1)
    print("  Data validation passed!")

    if args.dry_run:
        cmd = build_command(config, args)
        print("\n[DRY RUN] Would execute:")
        print(f"  {' '.join(cmd)}")
        neftune_status = "disabled" if args.no_neftune else f"alpha={args.neftune_alpha}"
        print(f"  NEFTune: {neftune_status}")
        return

    try:
        run_training_in_process(config, args)
    except KeyboardInterrupt:
        adapter_path = resolve_adapter_path(config)
        print("\n\nTraining interrupted by user.")
        print(f"Partial adapter may be saved in: {adapter_path}")
        sys.exit(130)
    except Exception as e:
        print(f"\nERROR: Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

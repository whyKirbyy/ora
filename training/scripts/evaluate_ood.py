#!/usr/bin/env python3
"""Evaluate fine-tuned Ora model on the out-of-distribution (OOD) test set.

Tests generalization to novel tools and devices not seen during training.

Usage:
    source training/.venv/bin/activate
    python scripts/evaluate_ood.py --mode mlx
    python scripts/evaluate_ood.py --mode mlx --no-adapter   # baseline comparison

Outputs:
    eval/ood_inference_outputs.jsonl   — inference results for Claude judge
    final/eval_results_ood.json        — standard eval metrics
"""

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml required. pip install pyyaml")
    sys.exit(1)

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
LORA_CONFIG = SCRIPT_DIR / "lora_config.yaml"
OOD_TEST_SET = TRAINING_DIR / "eval" / "ood_test_set.jsonl"
OOD_OUTPUTS = TRAINING_DIR / "eval" / "ood_inference_outputs.jsonl"
RESULTS_PATH = TRAINING_DIR / "final" / "eval_results_ood.json"

# Expected schemas per category
TOOL_CALLS_KEYS = {"status", "tool", "params", "missing", "question", "speak", "options"}
DEVICE_COMMANDS_KEYS = {"status", "actions", "missing", "question"}
CONVERSATION_KEYS = {"say", "question", "continue_conversation", "cancelled"}

SCHEMA_MAP = {
    "tool_calls": TOOL_CALLS_KEYS,
    "device_commands": DEVICE_COMMANDS_KEYS,
    "conversation": CONVERSATION_KEYS,
}


def load_lora_config() -> dict:
    with open(LORA_CONFIG, "r") as f:
        return yaml.safe_load(f)


def load_ood_examples(path: Path) -> list[dict]:
    """Load OOD test examples."""
    examples = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))
    return examples


def infer_mlx(model_name: str, adapter_path: str | None, system_prompt: str,
              user_input: str, max_tokens: int = 512) -> str:
    """Run inference using mlx-lm with optional LoRA adapter."""
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    if not hasattr(infer_mlx, "_cache"):
        infer_mlx._cache = {}

    cache_key = f"{model_name}:{adapter_path}"
    if cache_key not in infer_mlx._cache:
        print(f"  Loading model: {model_name}")
        if adapter_path:
            print(f"  Loading adapter: {adapter_path}")
        model, tokenizer = load(
            model_name,
            adapter_path=adapter_path if adapter_path else None,
        )
        infer_mlx._cache[cache_key] = (model, tokenizer)

    model, tokenizer = infer_mlx._cache[cache_key]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
    )

    greedy_sampler = make_sampler(temp=0.0)
    response = generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=greedy_sampler,
        verbose=False,
    )

    return response.strip()


def parse_json_response(raw: str) -> dict | None:
    """Try to parse JSON from a raw response string."""
    raw = raw.strip()

    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try extracting first {...}
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def evaluate_example(expected: dict, actual: dict | None, category: str) -> dict:
    """Compute metrics for a single example."""
    result = {
        "json_valid": actual is not None,
        "schema_match": False,
        "exact_match": False,
    }

    if actual is None:
        return result

    expected_keys = SCHEMA_MAP.get(category, set())
    if expected_keys:
        result["schema_match"] = expected_keys.issubset(set(actual.keys()))

    result["exact_match"] = actual == expected

    return result


def main():
    parser = argparse.ArgumentParser(description="OOD evaluation for Ora")
    parser.add_argument("--mode", choices=["mlx"], default="mlx")
    parser.add_argument("--no-adapter", action="store_true",
                        help="Run baseline (no adapter)")
    parser.add_argument("--adapter-path", default=None,
                        help="Override adapter path")
    parser.add_argument("--limit", type=int, default=0,
                        help="Evaluate only first N examples")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix for output files (e.g., '_baseline')")
    args = parser.parse_args()

    if not OOD_TEST_SET.exists():
        print(f"ERROR: OOD test set not found at {OOD_TEST_SET}")
        sys.exit(1)

    config = load_lora_config()
    model_name = config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")

    adapter_path = None
    if not args.no_adapter:
        adapter_path = args.adapter_path or str(TRAINING_DIR / "adapters")

    examples = load_ood_examples(OOD_TEST_SET)
    if args.limit:
        examples = examples[:args.limit]

    print(f"\n{'='*60}")
    print(f"OOD Evaluation: {len(examples)} examples")
    print(f"Model: {model_name}")
    print(f"Adapter: {adapter_path or 'NONE (baseline)'}")
    print(f"{'='*60}\n")

    # Output paths
    suffix = args.output_suffix or ("_baseline" if args.no_adapter else "")
    outputs_path = TRAINING_DIR / "eval" / f"ood_inference_outputs{suffix}.jsonl"
    results_path = TRAINING_DIR / "final" / f"eval_results_ood{suffix}.json"

    inference_outputs = []
    metrics = {
        "total": 0,
        "json_valid": 0,
        "schema_match": 0,
        "exact_match": 0,
        "by_category": defaultdict(lambda: {
            "total": 0, "json_valid": 0, "schema_match": 0, "exact_match": 0
        }),
        "novel_items": defaultdict(lambda: {
            "total": 0, "json_valid": 0, "schema_match": 0, "correct_selection": 0
        }),
    }

    start_time = time.time()

    for i, example in enumerate(examples):
        idx = example["index"]
        category = example["category"]
        user_input = example["user_input"]
        system_prompt = example["system_prompt"]
        expected = example["expected"]

        print(f"  [{i+1}/{len(examples)}] #{idx} [{category}] "
              f"\"{user_input[:50]}...\"", end="", flush=True)

        # Run inference
        raw = infer_mlx(model_name, adapter_path, system_prompt, user_input)
        actual = parse_json_response(raw)

        # Compute metrics
        eval_result = evaluate_example(expected, actual, category)

        # Check if the novel tool/device was correctly selected
        correct_selection = False
        if actual:
            if category == "tool_calls" and "tool" in expected:
                correct_selection = actual.get("tool") == expected["tool"]
            elif category == "device_commands" and "actions" in expected:
                expected_devices = {a["device"] for a in expected.get("actions", [])}
                actual_devices = {a.get("device") for a in actual.get("actions", [])}
                correct_selection = expected_devices == actual_devices

        # Identify novel item
        novel_item = None
        if category == "tool_calls" and expected.get("tool") in ["weather", "music_player", "reminder"]:
            novel_item = f"tool:{expected['tool']}"
        elif category == "device_commands":
            for a in expected.get("actions", []):
                if a["device"] in ["pool_heater", "robot_vacuum", "smart_blinds", "sprinkler_system"]:
                    novel_item = f"device:{a['device']}"
                    break

        # Update metrics
        metrics["total"] += 1
        cat_metrics = metrics["by_category"][category]
        cat_metrics["total"] += 1

        for key in ["json_valid", "schema_match", "exact_match"]:
            if eval_result[key]:
                metrics[key] += 1
                cat_metrics[key] += 1

        if novel_item:
            nm = metrics["novel_items"][novel_item]
            nm["total"] += 1
            if eval_result["json_valid"]:
                nm["json_valid"] += 1
            if eval_result["schema_match"]:
                nm["schema_match"] += 1
            if correct_selection:
                nm["correct_selection"] += 1

        status = "EXACT" if eval_result["exact_match"] else (
            "OK" if eval_result["schema_match"] else (
                "JSON" if eval_result["json_valid"] else "FAIL"))
        print(f" → {status}")

        # Build inference output record (same format as main eval)
        output_record = {
            "index": idx,
            "category": category,
            "user_input": user_input,
            "system_prompt": system_prompt[:200],  # truncate for readability
            "expected": expected,
            "actual": actual if actual else {},
            "actual_raw": raw,
            "json_valid": eval_result["json_valid"],
            "exact_match": eval_result["exact_match"],
        }
        inference_outputs.append(output_record)

    elapsed = time.time() - start_time

    # Write inference outputs for Claude judge
    with open(outputs_path, "w") as f:
        for record in inference_outputs:
            f.write(json.dumps(record) + "\n")
    print(f"\nInference outputs written to: {outputs_path}")

    # Convert defaultdicts to regular dicts for JSON serialization
    final_results = {
        "total": metrics["total"],
        "json_valid": metrics["json_valid"],
        "schema_match": metrics["schema_match"],
        "exact_match": metrics["exact_match"],
        "json_valid_rate": metrics["json_valid"] / max(1, metrics["total"]),
        "schema_match_rate": metrics["schema_match"] / max(1, metrics["total"]),
        "exact_match_rate": metrics["exact_match"] / max(1, metrics["total"]),
        "by_category": {},
        "novel_item_results": {},
        "elapsed_seconds": round(elapsed, 1),
        "model": model_name,
        "adapter": adapter_path,
    }

    for cat, data in metrics["by_category"].items():
        t = max(1, data["total"])
        final_results["by_category"][cat] = {
            "total": data["total"],
            "json_valid": data["json_valid"],
            "schema_match": data["schema_match"],
            "exact_match": data["exact_match"],
            "json_valid_rate": data["json_valid"] / t,
            "schema_match_rate": data["schema_match"] / t,
            "exact_match_rate": data["exact_match"] / t,
        }

    for item, data in metrics["novel_items"].items():
        t = max(1, data["total"])
        final_results["novel_item_results"][item] = {
            "total": data["total"],
            "json_valid": data["json_valid"],
            "schema_match": data["schema_match"],
            "correct_selection": data["correct_selection"],
            "correct_selection_rate": data["correct_selection"] / t,
        }

    with open(results_path, "w") as f:
        json.dump(final_results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"OOD EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Total: {metrics['total']}")
    print(f"JSON valid:    {metrics['json_valid']:3d} / {metrics['total']} "
          f"({metrics['json_valid']/max(1,metrics['total'])*100:.1f}%)")
    print(f"Schema match:  {metrics['schema_match']:3d} / {metrics['total']} "
          f"({metrics['schema_match']/max(1,metrics['total'])*100:.1f}%)")
    print(f"Exact match:   {metrics['exact_match']:3d} / {metrics['total']} "
          f"({metrics['exact_match']/max(1,metrics['total'])*100:.1f}%)")
    print()

    print("By Category:")
    for cat, data in sorted(metrics["by_category"].items()):
        t = max(1, data["total"])
        print(f"  {cat:18s} schema={data['schema_match']}/{data['total']} "
              f"({data['schema_match']/t*100:.0f}%) "
              f"exact={data['exact_match']}/{data['total']} "
              f"({data['exact_match']/t*100:.0f}%)")
    print()

    print("Novel Item Generalization:")
    for item, data in sorted(metrics["novel_items"].items()):
        t = max(1, data["total"])
        print(f"  {item:25s} correct_selection={data['correct_selection']}/{data['total']} "
              f"({data['correct_selection']/t*100:.0f}%) "
              f"schema={data['schema_match']}/{data['total']}")
    print()

    print(f"Elapsed: {elapsed:.1f}s")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()

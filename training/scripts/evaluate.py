#!/usr/bin/env python3
"""Evaluate fine-tuned Ora model on the validation set.

Runs inference on each val example using the fine-tuned model (via mlx-lm or
Ollama) and compares the output against expected JSON. Reports accuracy
metrics per category.

Metrics:
  - JSON validity: Can the response be parsed as JSON?
  - Schema match:  Does the JSON have the correct top-level keys?
  - Exact match:   Is the parsed JSON identical to the expected output?
  - Field accuracy: Per-field comparison (status, tool, device, etc.)

Usage:
    # Activate the venv first:
    source training/.venv/bin/activate

    # Evaluate with MLX-LM (adapter mode — no fuse needed):
    python scripts/evaluate.py --mode mlx

    # Evaluate with Ollama (after export):
    python scripts/evaluate.py --mode ollama --model ora

    # Evaluate only first N examples:
    python scripts/evaluate.py --mode mlx --limit 20

    # Use a specific adapter checkpoint:
    python scripts/evaluate.py --mode mlx --adapter-path adapters/0000250

    # Dry-run (show what would be evaluated):
    python scripts/evaluate.py --dry-run

    # Evaluate the base model (no adapter) as a baseline:
    python scripts/evaluate.py --mode mlx --no-adapter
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


def load_lora_config() -> dict:
    """Load the LoRA config YAML."""
    with open(LORA_CONFIG, "r") as f:
        return yaml.safe_load(f)


def load_val_examples(val_path: Path, limit: int = 0) -> list:
    """Load validation examples from mlx-lm chat format JSONL."""
    examples = []
    with open(val_path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"  WARNING: Skipping invalid JSON at line {line_num}: "
                      f"{line[:80]}...")
                continue
            examples.append(obj)
            if limit and len(examples) >= limit:
                break
    return examples


def categorize_example(example: dict) -> str:
    """Categorize an example based on its expected output structure."""
    messages = example.get("messages")
    if not messages or len(messages) < 1:
        return "unknown"

    # The assistant message is the last message
    assistant_msg = messages[-1].get("content", "")
    try:
        output = json.loads(assistant_msg)
    except (json.JSONDecodeError, TypeError):
        return "unknown"

    if "say" in output:
        return "conversation"
    elif "tool" in output:
        return "tool_calls"
    elif "actions" in output:
        return "device_commands"
    else:
        return "edge_cases"


# ── Inference backends ──────────────────────────────────────────────────────


def infer_mlx(model_name: str, adapter_path: str, system_prompt: str,
              user_input: str, max_tokens: int = 512) -> str:
    """Run inference using mlx-lm with optional LoRA adapter."""
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    # Cache model loading (first call loads, subsequent reuse)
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

    # mlx-lm 0.31+ uses sampler instead of temp kwarg
    # temp=0.0 → argmax (greedy, deterministic)
    greedy_sampler = make_sampler(temp=0.0)

    response = generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=greedy_sampler,
        verbose=False,
    )

    return response.strip()


def infer_ollama(model_name: str, system_prompt: str, user_input: str,
                 max_tokens: int = 512) -> str:
    """Run inference using Ollama API."""
    import requests

    payload = {
        "model": model_name,
        "prompt": f"{system_prompt}\n\n[USER]\n{user_input}",
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_predict": max_tokens,
        },
    }

    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR: {e}"


# ── Comparison logic ────────────────────────────────────────────────────────


def parse_json_response(text: str) -> tuple:
    """Try to parse the model's response as JSON.

    Returns (parsed_dict_or_None, is_valid_json: bool)
    """
    # Strip markdown code blocks if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first and last lines (```json and ```)
        lines = [l for l in lines[1:] if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    # Find JSON object boundaries
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        return None, False

    json_str = cleaned[start:end + 1]
    try:
        return json.loads(json_str), True
    except json.JSONDecodeError:
        # Try fixing trailing commas
        fixed = re.sub(r',\s*([}\]])', r'\1', json_str)
        try:
            return json.loads(fixed), True
        except json.JSONDecodeError:
            return None, False


def get_expected_keys(category: str) -> set:
    """Return the expected top-level keys for each output format."""
    if category == "tool_calls":
        return {"status", "tool", "params"}  # minimum required
    elif category == "device_commands":
        return {"status", "actions"}
    elif category == "conversation":
        return {"say", "continue_conversation", "cancelled"}
    else:
        return set()


def compare_outputs(expected: dict, actual: dict, category: str) -> dict:
    """Compare expected vs actual JSON output field by field.

    Returns a dict of field-level results.
    """
    results = {}

    if category in ("tool_calls", "edge_cases") and "tool" in expected:
        # Tool format comparison
        results["status"] = expected.get("status") == actual.get("status")
        results["tool"] = expected.get("tool") == actual.get("tool")

        # Params comparison (flexible — order doesn't matter)
        exp_params = expected.get("params") or {}
        act_params = actual.get("params") or {}
        if isinstance(exp_params, dict) and isinstance(act_params, dict):
            results["params_keys"] = set(exp_params.keys()) == set(act_params.keys())
            # Short-circuit: both empty means perfect match
            if not exp_params and not act_params:
                results["params_values"] = 1.0
            else:
                # Check each param value
                param_matches = 0
                param_total = max(len(exp_params), 1)
                for k in exp_params:
                    if k in act_params:
                        ev = exp_params[k]
                        av = act_params[k]
                        if ev == av:
                            param_matches += 1
                        elif ev is not None and av is not None and \
                                str(ev).lower() == str(av).lower():
                            param_matches += 1
                results["params_values"] = param_matches / param_total
        else:
            results["params_keys"] = False
            results["params_values"] = 0.0

        # Missing / question (important for needs_info)
        if expected.get("status") == "needs_info":
            results["has_question"] = bool(actual.get("question"))
            results["has_missing"] = actual.get("missing") is not None

    elif category in ("device_commands", "edge_cases") and "actions" in expected:
        # Device format comparison
        results["status"] = expected.get("status") == actual.get("status")

        exp_actions = expected.get("actions") or []
        act_actions = actual.get("actions") or []
        results["action_count"] = len(exp_actions) == len(act_actions)

        # Compare actions (order-independent: match by device+property)
        action_matches = 0
        used_indices = set()
        for exp_act in exp_actions:
            best_match = False
            for j, act_act in enumerate(act_actions):
                if j in used_indices:
                    continue
                if (exp_act.get("device") == act_act.get("device") and
                    exp_act.get("property") == act_act.get("property")):
                    # Device and property match — compare value
                    ev = exp_act.get("value")
                    av = act_act.get("value")
                    if ev == av:
                        best_match = True
                    elif ev is not None and av is not None and \
                            str(ev).lower() == str(av).lower():
                        best_match = True
                    if best_match:
                        used_indices.add(j)
                        break
            if best_match:
                action_matches += 1

        results["action_accuracy"] = (
            action_matches / len(exp_actions) if exp_actions else 1.0
        )

        if expected.get("status") == "needs_info":
            results["has_question"] = bool(actual.get("question"))

    elif category == "conversation" or "say" in expected:
        # Conversation format comparison
        results["has_say"] = "say" in actual and isinstance(actual.get("say"), str)
        results["continue_conversation"] = (
            expected.get("continue_conversation") == actual.get("continue_conversation")
        )
        results["cancelled"] = expected.get("cancelled") == actual.get("cancelled")
        # We don't compare exact say text — only structure and flags

    return results


# ── Evaluation loop ─────────────────────────────────────────────────────────


def run_evaluation(examples: list, infer_fn, args) -> dict:
    """Run evaluation on all examples and collect metrics."""
    results = {
        "total": len(examples),
        "json_valid": 0,
        "schema_match": 0,
        "schema_exact": 0,
        "exact_match": 0,
        "by_category": defaultdict(lambda: {
            "total": 0, "json_valid": 0, "schema_match": 0,
            "schema_exact": 0,
            "exact_match": 0, "field_results": defaultdict(list),
        }),
        "errors": [],
        "timings": [],
    }

    for i, example in enumerate(examples):
        messages = example.get("messages", [])
        if len(messages) < 3:
            results["errors"].append({
                "index": i, "category": "unknown",
                "user_input": "(malformed)", "error": "Expected >=3 messages, "
                f"got {len(messages)}",
            })
            continue
        system_prompt = messages[0]["content"]
        user_input = messages[1]["content"]
        expected_text = messages[2]["content"]

        category = categorize_example(example)
        cat_results = results["by_category"][category]
        cat_results["total"] += 1

        # Determine max tokens based on category
        if category == "tool_calls":
            max_tokens = 200
        elif category == "device_commands":
            max_tokens = 256
        elif category == "conversation":
            max_tokens = 512
        else:
            max_tokens = 256

        # Run inference
        t0 = time.time()
        try:
            actual_text = infer_fn(system_prompt, user_input, max_tokens)
        except Exception as e:
            results["errors"].append({
                "index": i, "category": category,
                "user_input": user_input, "error": str(e),
            })
            continue
        elapsed = time.time() - t0
        results["timings"].append(elapsed)

        # Parse expected and actual
        expected, _ = parse_json_response(expected_text)
        actual, json_ok = parse_json_response(actual_text)

        # Metric 1: JSON validity
        if json_ok:
            results["json_valid"] += 1
            cat_results["json_valid"] += 1

        # Metric 2: Schema match (required keys present) + schema exact (no extra keys)
        if actual and expected:
            expected_keys = get_expected_keys(category)
            actual_keys = set(actual.keys())
            if expected_keys.issubset(actual_keys):
                results["schema_match"] += 1
                cat_results["schema_match"] += 1
                # Also check for exact schema (no spurious extra keys)
                if actual_keys == set(expected.keys()):
                    results["schema_exact"] += 1
                    cat_results["schema_exact"] += 1

        # Metric 3: Exact match
        if expected == actual:
            results["exact_match"] += 1
            cat_results["exact_match"] += 1

        # Metric 4: Field-level comparison
        if actual and expected:
            field_results = compare_outputs(expected, actual, category)
            for field, value in field_results.items():
                cat_results["field_results"][field].append(value)

        # Save raw inference output for Claude-as-judge
        if hasattr(args, 'dump_outputs') and args.dump_outputs:
            if "_outputs" not in results:
                results["_outputs"] = []
            results["_outputs"].append({
                "index": i,
                "category": category,
                "user_input": user_input,
                "system_prompt": system_prompt[:200],  # truncated for readability
                "expected": expected,
                "actual": actual,
                "actual_raw": actual_text,
                "json_valid": json_ok,
                "exact_match": expected == actual,
            })

        # Progress
        status = "OK" if json_ok else "FAIL"
        exact = "EXACT" if expected == actual else ""
        print(f"  [{i+1:3d}/{len(examples)}] {category:18s} | {status:4s} {exact:5s} | "
              f"{elapsed:.1f}s | {user_input[:50]}")

        # Show mismatch details for non-exact matches (first 5 per category)
        if actual and expected and expected != actual and cat_results.get("_shown_mismatches", 0) < 5:
            cat_results["_shown_mismatches"] = cat_results.get("_shown_mismatches", 0) + 1
            # Show key differences
            diff_keys = []
            for k in set(list(expected.keys()) + list(actual.keys())):
                if expected.get(k) != actual.get(k):
                    diff_keys.append(k)
            if diff_keys:
                print(f"         Diff keys: {diff_keys}")
                for k in diff_keys[:3]:
                    print(f"           {k}: expected={expected.get(k)!r}  got={actual.get(k)!r}")

    return results


def print_results(results: dict):
    """Print evaluation results summary."""
    total = results["total"]
    if total == 0:
        print("No examples evaluated.")
        return

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    # Overall metrics
    json_rate = results["json_valid"] / total * 100
    schema_rate = results["schema_match"] / total * 100
    schema_exact_rate = results.get("schema_exact", 0) / total * 100
    exact_rate = results["exact_match"] / total * 100

    print(f"\n  Total examples:    {total}")
    print(f"  JSON valid:        {results['json_valid']:3d} / {total} ({json_rate:.1f}%)")
    print(f"  Schema match:      {results['schema_match']:3d} / {total} ({schema_rate:.1f}%)")
    print(f"  Schema exact:      {results.get('schema_exact', 0):3d} / {total} ({schema_exact_rate:.1f}%)")
    print(f"  Exact match:       {results['exact_match']:3d} / {total} ({exact_rate:.1f}%)")

    # Timing
    if results["timings"]:
        timings = sorted(results["timings"])
        avg_time = sum(timings) / len(timings)
        p50 = timings[len(timings) // 2]
        p95 = timings[int(len(timings) * 0.95)]
        print(f"\n  Avg inference time: {avg_time:.1f}s")
        print(f"  P50 inference time: {p50:.1f}s")
        print(f"  P95 inference time: {p95:.1f}s")
        print(f"  Total eval time:    {sum(timings):.0f}s ({sum(timings)/60:.1f} min)")

    # Per-category breakdown
    print(f"\n  {'Category':<20} {'Total':>5} {'JSON%':>6} {'Schema%':>8} {'SchExact%':>10} {'Exact%':>7}")
    print(f"  {'-'*20} {'-'*5} {'-'*6} {'-'*8} {'-'*10} {'-'*7}")

    for category in sorted(results["by_category"].keys()):
        cat = results["by_category"][category]
        ct = cat["total"]
        if ct == 0:
            continue
        jr = cat["json_valid"] / ct * 100
        sr = cat["schema_match"] / ct * 100
        se = cat.get("schema_exact", 0) / ct * 100
        er = cat["exact_match"] / ct * 100
        print(f"  {category:<20} {ct:>5} {jr:>5.1f}% {sr:>7.1f}% {se:>9.1f}% {er:>6.1f}%")

    # Field-level accuracy per category
    print(f"\n  Field-level accuracy:")
    for category in sorted(results["by_category"].keys()):
        cat = results["by_category"][category]
        fields = cat["field_results"]
        if not fields:
            continue
        print(f"\n    {category}:")
        for field, values in sorted(fields.items()):
            if not values:
                continue
            if isinstance(values[0], bool):
                acc = sum(values) / len(values) * 100
                print(f"      {field:<25} {acc:5.1f}% ({sum(values)}/{len(values)})")
            elif isinstance(values[0], (int, float)):
                avg = sum(values) / len(values) * 100
                print(f"      {field:<25} {avg:5.1f}% avg")

    # Errors
    if results["errors"]:
        print(f"\n  Errors: {len(results['errors'])}")
        for err in results["errors"][:5]:
            print(f"    [{err['index']}] {err['category']}: {err['error'][:80]}")

    print("\n" + "=" * 70)

    # Pass/fail summary
    if json_rate >= 95 and schema_rate >= 90 and exact_rate >= 40:
        print("RESULT: PASS - Model produces valid structured output")
    elif json_rate >= 80 and schema_rate >= 70:
        print("RESULT: MARGINAL - Some JSON/schema errors, may need more training")
    else:
        print("RESULT: FAIL - Model is not producing valid JSON consistently")
    print("=" * 70)


def save_results(results: dict, output_path: Path):
    """Save evaluation results to JSON."""
    # Convert defaultdicts to regular dicts for serialization
    total = results["total"]
    serializable = {
        "total": total,
        "json_valid": results["json_valid"],
        "schema_match": results["schema_match"],
        "schema_exact": results.get("schema_exact", 0),
        "exact_match": results["exact_match"],
        "json_valid_pct": results["json_valid"] / total * 100 if total else 0,
        "schema_match_pct": results["schema_match"] / total * 100 if total else 0,
        "schema_exact_pct": results.get("schema_exact", 0) / total * 100 if total else 0,
        "exact_match_pct": results["exact_match"] / total * 100 if total else 0,
        "errors": results["errors"],
        "by_category": {},
    }

    if results["timings"]:
        serializable["avg_time_s"] = sum(results["timings"]) / len(results["timings"])
        serializable["total_time_s"] = sum(results["timings"])

    for cat, data in results["by_category"].items():
        ct = data["total"]
        serializable["by_category"][cat] = {
            "total": ct,
            "json_valid": data["json_valid"],
            "schema_match": data["schema_match"],
            "schema_exact": data.get("schema_exact", 0),
            "exact_match": data["exact_match"],
            "json_valid_pct": data["json_valid"] / ct * 100 if ct else 0,
            "schema_match_pct": data["schema_match"] / ct * 100 if ct else 0,
            "schema_exact_pct": data.get("schema_exact", 0) / ct * 100 if ct else 0,
            "exact_match_pct": data["exact_match"] / ct * 100 if ct else 0,
            "field_accuracy": {
                field: (sum(v) / len(v) * 100 if v else 0)
                for field, v in data["field_results"].items()
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to: {output_path}")


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned Ora model on validation set"
    )
    parser.add_argument(
        "--mode", choices=["mlx", "ollama"], default="mlx",
        help="Inference backend (default: mlx)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name/path (default: from lora_config.yaml for mlx, 'ora' for ollama)"
    )
    parser.add_argument(
        "--adapter-path", type=str, default=None,
        help="Path to LoRA adapter (default: from lora_config.yaml)"
    )
    parser.add_argument(
        "--no-adapter", action="store_true",
        help="Evaluate base model without adapter (baseline comparison)"
    )
    parser.add_argument(
        "--val-file", type=str, default=None,
        help="Path to validation JSONL (default: final/mlx/valid.jsonl)"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Evaluate only first N examples (0 = all)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save results JSON (default: final/eval_results.json)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be evaluated without running inference"
    )
    parser.add_argument(
        "--dump-outputs", type=str, default=None,
        help="Save all (expected, actual) pairs to a JSONL file for Claude-as-judge"
    )

    args = parser.parse_args()

    # Load config
    config = load_lora_config()

    # Resolve paths
    if args.val_file:
        val_path = Path(args.val_file)
    else:
        val_path = TRAINING_DIR / "final" / "mlx" / "valid.jsonl"

    if not val_path.exists():
        print(f"ERROR: Validation file not found: {val_path}")
        print("Run prepare.py first.")
        sys.exit(1)

    model_name = args.model or config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")

    if args.no_adapter:
        adapter_path = None
    elif args.adapter_path:
        adapter_path = args.adapter_path
    else:
        adapter_rel = config.get("adapter_path", "../adapters")
        adapter_path = str((SCRIPT_DIR / adapter_rel).resolve())

    output_path = Path(args.output) if args.output else TRAINING_DIR / "final" / "eval_results.json"

    # Load examples
    examples = load_val_examples(val_path, args.limit)

    # Category breakdown
    cats = Counter(categorize_example(ex) for ex in examples)

    print("=" * 70)
    print("Ora Model Evaluation")
    print("=" * 70)
    print(f"  Mode:           {args.mode}")
    print(f"  Model:          {model_name}")
    print(f"  Adapter:        {adapter_path or '(none — baseline)'}")
    print(f"  Val examples:   {len(examples)}")
    for cat, count in sorted(cats.items()):
        print(f"    {cat}: {count}")
    print(f"  Output:         {output_path}")
    print("=" * 70)

    if args.dry_run:
        print("\n[DRY RUN] Would evaluate the above configuration.")
        print("\nExample inputs:")
        for ex in examples[:5]:
            user = ex["messages"][1]["content"]
            cat = categorize_example(ex)
            print(f"  [{cat}] {user[:60]}")
        return

    # Create inference function
    if args.mode == "mlx":
        if adapter_path and not Path(adapter_path).exists():
            print(f"\nERROR: Adapter path not found: {adapter_path}")
            print("Run fine_tune.py first, or use --no-adapter for baseline.")
            sys.exit(1)

        def infer_fn(system_prompt, user_input, max_tokens):
            return infer_mlx(model_name, adapter_path, system_prompt,
                           user_input, max_tokens)
    else:
        if args.model is None:
            model_name = "ora"

        def infer_fn(system_prompt, user_input, max_tokens):
            return infer_ollama(model_name, system_prompt,
                              user_input, max_tokens)

    # Run evaluation
    print(f"\nRunning evaluation...")
    try:
        results = run_evaluation(examples, infer_fn, args)
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted.")
        sys.exit(130)

    # Print and save results
    print_results(results)
    save_results(results, output_path)

    # Dump raw outputs for Claude-as-judge
    if args.dump_outputs and "_outputs" in results:
        dump_path = Path(args.dump_outputs)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dump_path, "w") as f:
            for output in results["_outputs"]:
                f.write(json.dumps(output) + "\n")
        print(f"\nInference outputs dumped to: {dump_path} ({len(results['_outputs'])} examples)")


if __name__ == "__main__":
    main()

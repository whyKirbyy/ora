#!/usr/bin/env python3
"""CheckList-style invariance & directional evaluation for Ora.

Implements two test types from the CheckList methodology (Ribeiro et al., 2020):

  INV (Invariance): Paraphrased inputs that should produce the SAME structured
      output on specified fields. Tests that the model isn't brittle to
      surface-level rephrasing.

  DIR (Directional): Minimal perturbations that should change output in a
      PREDICTABLE way — e.g., "turn ON" → "turn OFF" should only flip the
      value field while keeping device and property identical.

Usage:
    source training/.venv/bin/activate

    # Evaluate with fine-tuned adapter (default):
    python scripts/evaluate_checklist.py --mode mlx

    # Evaluate base model (no adapter) for comparison:
    python scripts/evaluate_checklist.py --mode mlx --no-adapter

    # Limit to specific test type or category:
    python scripts/evaluate_checklist.py --mode mlx --test-type invariance
    python scripts/evaluate_checklist.py --mode mlx --category device_commands

    # Use a specific adapter checkpoint:
    python scripts/evaluate_checklist.py --mode mlx --adapter-path adapters/0001000

    # Dry-run (show test summary without inference):
    python scripts/evaluate_checklist.py --dry-run
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml required. pip install pyyaml")
    sys.exit(1)


SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
LORA_CONFIG = SCRIPT_DIR / "lora_config.yaml"
CHECKLIST_PATH = TRAINING_DIR / "eval" / "checklist_tests.jsonl"

# Sentinel for missing fields (module-level so all comparisons use same object)
_MISSING = object()

# System prompt files (condensed versions used in training)
PROMPT_MAP = {
    "tool": TRAINING_DIR / "prompts" / "tool_system_condensed.txt",
    "agentic": TRAINING_DIR / "prompts" / "agentic_system_condensed.txt",
    "conversation": TRAINING_DIR / "prompts" / "conversation_system_condensed.txt",
}


# ── Helpers ─────────────────────────────────────────────────────────────────


def load_lora_config() -> dict:
    """Load the LoRA config YAML."""
    with open(LORA_CONFIG, "r") as f:
        return yaml.safe_load(f)


def load_system_prompt(prompt_key: str) -> str:
    """Load a system prompt file by key name."""
    path = PROMPT_MAP.get(prompt_key)
    if not path or not path.exists():
        raise FileNotFoundError(
            f"System prompt not found for key '{prompt_key}'. "
            f"Expected at: {path}"
        )
    return path.read_text().strip()


def load_checklist_tests(path: Path) -> list[dict]:
    """Load checklist test cases from JSONL."""
    tests = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tests.append(obj)
            except json.JSONDecodeError:
                print(f"  WARNING: Skipping invalid JSON at line {line_num}")
    return tests


def parse_json_response(text: str) -> tuple[dict | None, bool]:
    """Try to parse model response as JSON.

    Returns (parsed_dict_or_None, is_valid_json).
    """
    cleaned = text.strip()
    # Strip markdown code blocks if present
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [ln for ln in lines[1:] if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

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


def resolve_field(obj: dict, field_path: str):
    """Resolve a dotted/bracketed field path against a dict.

    Supports paths like:
      "status"
      "params.duration"
      "actions[0].device"
      "actions[0].value"

    Returns the value, or _MISSING sentinel if not found.
    """
    parts = re.split(r'\.', field_path)
    current = obj
    for part in parts:
        # Check for array index: e.g. "actions[0]"
        m = re.match(r'^(\w+)\[(\d+)\]$', part)
        if m:
            key, idx = m.group(1), int(m.group(2))
            if not isinstance(current, dict) or key not in current:
                return _MISSING
            arr = current[key]
            if not isinstance(arr, list) or idx >= len(arr):
                return _MISSING
            current = arr[idx]
        else:
            if not isinstance(current, dict) or part not in current:
                return _MISSING
            current = current[part]
    return current


def values_equal(a, b) -> bool:
    """Compare two values with loose string matching."""
    if a == b:
        return True
    # Loose comparison: stringify both and compare case-insensitive
    if a is not None and b is not None:
        return str(a).lower().strip() == str(b).lower().strip()
    return False


# ── Inference backends ──────────────────────────────────────────────────────


def infer_mlx(model_name: str, adapter_path: str | None,
              system_prompt: str, user_input: str,
              max_tokens: int = 256) -> str:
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


def infer_ollama(model_name: str, system_prompt: str,
                 user_input: str, max_tokens: int = 256) -> str:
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


# ── Test evaluation logic ──────────────────────────────────────────────────


def evaluate_invariance(test: dict, output_a: dict | None,
                        output_b: dict | None) -> dict:
    """Evaluate an invariance test: specified fields must match between A and B.

    Returns a result dict with pass/fail and per-field details.
    """
    result = {
        "test_id": test["test_id"],
        "test_type": "invariance",
        "category": test["category"],
        "passed": False,
        "field_results": {},
        "description": test.get("description", ""),
    }

    if output_a is None or output_b is None:
        result["error"] = "One or both outputs failed JSON parsing"
        return result

    all_match = True
    for field in test["expected_match_fields"]:
        val_a = resolve_field(output_a, field)
        val_b = resolve_field(output_b, field)

        a_missing = val_a is _MISSING
        b_missing = val_b is _MISSING

        if a_missing and b_missing:
            # Both missing — treat as match (both absent)
            result["field_results"][field] = {
                "match": True, "a": None, "b": None, "note": "both absent"
            }
        elif a_missing or b_missing:
            result["field_results"][field] = {
                "match": False,
                "a": None if a_missing else val_a,
                "b": None if b_missing else val_b,
            }
            all_match = False
        elif values_equal(val_a, val_b):
            result["field_results"][field] = {
                "match": True,
                "a": val_a,
                "b": val_b,
            }
        else:
            result["field_results"][field] = {
                "match": False,
                "a": val_a,
                "b": val_b,
            }
            all_match = False

    result["passed"] = all_match
    return result


def evaluate_directional(test: dict, output_a: dict | None,
                         output_b: dict | None) -> dict:
    """Evaluate a directional test.

    The specified field must change as expected (from → to),
    and other specified fields must remain the same.
    """
    result = {
        "test_id": test["test_id"],
        "test_type": "directional",
        "category": test["category"],
        "passed": False,
        "change_correct": False,
        "same_fields_correct": False,
        "field_results": {},
        "description": test.get("description", ""),
    }

    if output_a is None or output_b is None:
        result["error"] = "One or both outputs failed JSON parsing"
        return result

    # Check the expected change
    change = test["expected_change"]
    change_field = change["field"]
    val_a = resolve_field(output_a, change_field)
    val_b = resolve_field(output_b, change_field)

    a_missing = val_a is _MISSING
    b_missing = val_b is _MISSING

    change_ok = False
    if a_missing or b_missing:
        result["field_results"][change_field] = {
            "change_detected": False,
            "a": None if a_missing else val_a,
            "b": None if b_missing else val_b,
            "note": "field missing in one output",
        }
    else:
        # Support exact match or contains match
        if "from" in change and "to" in change:
            a_ok = values_equal(val_a, change["from"])
            b_ok = values_equal(val_b, change["to"])
            change_ok = a_ok and b_ok
            result["field_results"][change_field] = {
                "change_detected": change_ok,
                "a": val_a,
                "b": val_b,
                "expected_from": change["from"],
                "expected_to": change["to"],
            }
        elif "from_contains" in change and "to_contains" in change:
            a_ok = change["from_contains"].lower() in str(val_a).lower()
            b_ok = change["to_contains"].lower() in str(val_b).lower()
            change_ok = a_ok and b_ok
            result["field_results"][change_field] = {
                "change_detected": change_ok,
                "a": val_a,
                "b": val_b,
                "expected_a_contains": change["from_contains"],
                "expected_b_contains": change["to_contains"],
            }

    result["change_correct"] = change_ok

    # Check that specified same_fields haven't changed
    same_ok = True
    for field in test.get("expected_same_fields", []):
        sa = resolve_field(output_a, field)
        sb = resolve_field(output_b, field)

        sa_missing = sa is _MISSING
        sb_missing = sb is _MISSING

        if sa_missing and sb_missing:
            result["field_results"][field] = {
                "same": True, "a": None, "b": None, "note": "both absent"
            }
        elif sa_missing or sb_missing:
            result["field_results"][field] = {
                "same": False,
                "a": None if sa_missing else sa,
                "b": None if sb_missing else sb,
            }
            same_ok = False
        elif values_equal(sa, sb):
            result["field_results"][field] = {
                "same": True, "a": sa, "b": sb,
            }
        else:
            result["field_results"][field] = {
                "same": False, "a": sa, "b": sb,
            }
            same_ok = False

    result["same_fields_correct"] = same_ok
    result["passed"] = change_ok and same_ok
    return result


# ── Main evaluation loop ───────────────────────────────────────────────────


def run_checklist(tests: list[dict], infer_fn, args) -> dict:
    """Run all checklist tests and collect results."""
    # Pre-load system prompts
    prompt_cache = {}
    for key in PROMPT_MAP:
        try:
            prompt_cache[key] = load_system_prompt(key)
        except FileNotFoundError as e:
            print(f"  WARNING: {e}")

    results = {
        "total": len(tests),
        "inv_total": 0, "inv_pass": 0,
        "dir_total": 0, "dir_pass": 0,
        "by_category": defaultdict(lambda: {
            "inv_total": 0, "inv_pass": 0,
            "dir_total": 0, "dir_pass": 0,
        }),
        "failures": [],
        "all_results": [],
        "timings": [],
        "json_failures": 0,
    }

    for i, test in enumerate(tests):
        test_id = test["test_id"]
        test_type = test["test_type"]
        category = test["category"]
        cat_results = results["by_category"][category]

        # Resolve system prompt
        prompt_key = test["system_prompt"]
        system_prompt = prompt_cache.get(prompt_key, "")
        if not system_prompt:
            print(f"  [{i+1:3d}] SKIP {test_id}: missing prompt '{prompt_key}'")
            continue

        # Determine max tokens by category
        max_tokens = {"tool_calls": 200, "device_commands": 256,
                      "conversation": 512}.get(category, 256)

        # Run inference on both inputs
        t0 = time.time()
        try:
            raw_a = infer_fn(system_prompt, test["input_a"], max_tokens)
            raw_b = infer_fn(system_prompt, test["input_b"], max_tokens)
        except Exception as e:
            print(f"  [{i+1:3d}] ERROR {test_id}: {e}")
            results["failures"].append({
                "test_id": test_id, "error": str(e),
            })
            continue
        elapsed = time.time() - t0
        results["timings"].append(elapsed)

        # Parse outputs
        output_a, ok_a = parse_json_response(raw_a)
        output_b, ok_b = parse_json_response(raw_b)

        if not ok_a or not ok_b:
            results["json_failures"] += 1

        # Evaluate based on test type
        if test_type == "invariance":
            results["inv_total"] += 1
            cat_results["inv_total"] += 1
            eval_result = evaluate_invariance(test, output_a, output_b)
            if eval_result["passed"]:
                results["inv_pass"] += 1
                cat_results["inv_pass"] += 1
        elif test_type == "directional":
            results["dir_total"] += 1
            cat_results["dir_total"] += 1
            eval_result = evaluate_directional(test, output_a, output_b)
            if eval_result["passed"]:
                results["dir_pass"] += 1
                cat_results["dir_pass"] += 1
        else:
            print(f"  [{i+1:3d}] SKIP {test_id}: unknown test_type '{test_type}'")
            continue

        # Attach raw outputs for debugging
        eval_result["input_a"] = test["input_a"]
        eval_result["input_b"] = test["input_b"]
        eval_result["raw_a"] = raw_a
        eval_result["raw_b"] = raw_b
        eval_result["output_a"] = output_a
        eval_result["output_b"] = output_b

        results["all_results"].append(eval_result)

        if not eval_result["passed"]:
            results["failures"].append(eval_result)

        # Progress
        status = "PASS" if eval_result["passed"] else "FAIL"
        print(f"  [{i+1:3d}/{len(tests)}] {status} | {test_type:11s} | "
              f"{category:17s} | {test_id}")

    return results


def print_results(results: dict):
    """Print checklist evaluation summary."""
    print("\n" + "=" * 74)
    print("CHECKLIST EVALUATION RESULTS")
    print("=" * 74)

    total = results["total"]
    print(f"\n  Total tests:       {total}")
    print(f"  JSON parse fails:  {results['json_failures']}")

    # Invariance summary
    inv_t = results["inv_total"]
    inv_p = results["inv_pass"]
    inv_pct = (inv_p / inv_t * 100) if inv_t else 0
    print(f"\n  INVARIANCE (INV):  {inv_p:3d} / {inv_t:3d} ({inv_pct:.1f}%)")

    # Directional summary
    dir_t = results["dir_total"]
    dir_p = results["dir_pass"]
    dir_pct = (dir_p / dir_t * 100) if dir_t else 0
    print(f"  DIRECTIONAL (DIR): {dir_p:3d} / {dir_t:3d} ({dir_pct:.1f}%)")

    # Combined
    combined_p = inv_p + dir_p
    combined_t = inv_t + dir_t
    combined_pct = (combined_p / combined_t * 100) if combined_t else 0
    print(f"  COMBINED:          {combined_p:3d} / {combined_t:3d} ({combined_pct:.1f}%)")

    # Timing
    if results["timings"]:
        timings = sorted(results["timings"])
        avg = sum(timings) / len(timings)
        print(f"\n  Avg time/test pair: {avg:.1f}s")
        print(f"  Total eval time:    {sum(timings):.0f}s ({sum(timings)/60:.1f} min)")

    # Per-category breakdown
    print(f"\n  {'Category':<20} {'INV Pass':>10} {'INV %':>7} "
          f"{'DIR Pass':>10} {'DIR %':>7}")
    print(f"  {'-'*20} {'-'*10} {'-'*7} {'-'*10} {'-'*7}")

    for category in sorted(results["by_category"].keys()):
        cat = results["by_category"][category]
        it = cat["inv_total"]
        ip = cat["inv_pass"]
        ipct = (ip / it * 100) if it else 0
        dt = cat["dir_total"]
        dp = cat["dir_pass"]
        dpct = (dp / dt * 100) if dt else 0
        print(f"  {category:<20} {ip:>3}/{it:<3}     {ipct:>5.1f}% "
              f"{dp:>3}/{dt:<3}     {dpct:>5.1f}%")

    # Show failures (up to 15)
    failures = [f for f in results["failures"] if "error" not in f]
    if failures:
        print(f"\n  FAILURES ({len(failures)} total, showing up to 15):")
        print(f"  {'-'*70}")
        for f in failures[:15]:
            test_id = f["test_id"]
            desc = f.get("description", "")
            print(f"\n    {test_id}: {desc}")
            print(f"      A: {f.get('input_a', '')[:60]}")
            print(f"      B: {f.get('input_b', '')[:60]}")

            for field, detail in f.get("field_results", {}).items():
                if f["test_type"] == "invariance":
                    if not detail.get("match", True):
                        print(f"      MISMATCH {field}: "
                              f"A={detail.get('a')!r}  B={detail.get('b')!r}")
                elif f["test_type"] == "directional":
                    if not detail.get("change_detected", True) and \
                       not detail.get("same", True):
                        print(f"      PROBLEM  {field}: "
                              f"A={detail.get('a')!r}  B={detail.get('b')!r}")
                    elif "change_detected" in detail and \
                         not detail["change_detected"]:
                        print(f"      NO CHANGE {field}: "
                              f"A={detail.get('a')!r}  B={detail.get('b')!r}  "
                              f"expected A={detail.get('expected_from', detail.get('expected_a_contains'))!r} "
                              f"B={detail.get('expected_to', detail.get('expected_b_contains'))!r}")
                    elif "same" in detail and not detail["same"]:
                        print(f"      CHANGED  {field}: "
                              f"A={detail.get('a')!r}  B={detail.get('b')!r} "
                              f"(should be same)")

    # Errors
    errors = [f for f in results["failures"] if "error" in f and
              "field_results" not in f]
    if errors:
        print(f"\n  ERRORS ({len(errors)}):")
        for err in errors[:5]:
            print(f"    {err.get('test_id', '?')}: {err['error'][:80]}")

    print("\n" + "=" * 74)

    # Pass/fail verdict
    if inv_pct >= 85 and dir_pct >= 80:
        print("VERDICT: PASS - Model shows strong invariance and directionality")
    elif inv_pct >= 70 and dir_pct >= 60:
        print("VERDICT: MARGINAL - Some invariance/directional failures")
    else:
        print("VERDICT: FAIL - Model is brittle to paraphrases or perturbations")
    print("=" * 74)


def save_results(results: dict, output_path: Path):
    """Save checklist results to JSON."""
    inv_t = results["inv_total"]
    dir_t = results["dir_total"]

    serializable = {
        "total_tests": results["total"],
        "json_failures": results["json_failures"],
        "invariance": {
            "total": inv_t,
            "passed": results["inv_pass"],
            "pass_rate": (results["inv_pass"] / inv_t * 100) if inv_t else 0,
        },
        "directional": {
            "total": dir_t,
            "passed": results["dir_pass"],
            "pass_rate": (results["dir_pass"] / dir_t * 100) if dir_t else 0,
        },
        "by_category": {},
    }

    if results["timings"]:
        serializable["avg_time_per_pair_s"] = (
            sum(results["timings"]) / len(results["timings"])
        )
        serializable["total_time_s"] = sum(results["timings"])

    for cat, data in results["by_category"].items():
        it = data["inv_total"]
        dt = data["dir_total"]
        serializable["by_category"][cat] = {
            "invariance_total": it,
            "invariance_passed": data["inv_pass"],
            "invariance_pct": (data["inv_pass"] / it * 100) if it else 0,
            "directional_total": dt,
            "directional_passed": data["dir_pass"],
            "directional_pct": (data["dir_pass"] / dt * 100) if dt else 0,
        }

    # Include failure details
    serializable["failures"] = []
    for f in results["failures"]:
        entry = {
            "test_id": f.get("test_id"),
            "test_type": f.get("test_type"),
            "category": f.get("category"),
            "description": f.get("description"),
            "input_a": f.get("input_a"),
            "input_b": f.get("input_b"),
        }
        if "error" in f and "field_results" not in f:
            entry["error"] = f["error"]
        else:
            entry["field_results"] = {}
            for field, detail in f.get("field_results", {}).items():
                # Serialize only non-passing fields
                if "match" in detail and not detail["match"]:
                    entry["field_results"][field] = detail
                elif "change_detected" in detail and not detail["change_detected"]:
                    entry["field_results"][field] = detail
                elif "same" in detail and not detail["same"]:
                    entry["field_results"][field] = detail
        serializable["failures"].append(entry)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")


def save_details(results: dict, output_path: Path):
    """Save per-test details to JSONL for downstream analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results["all_results"]:
            # Slim down for storage
            entry = {
                "test_id": r["test_id"],
                "test_type": r["test_type"],
                "category": r["category"],
                "passed": r["passed"],
                "input_a": r["input_a"],
                "input_b": r["input_b"],
                "output_a": r.get("output_a"),
                "output_b": r.get("output_b"),
                "field_results": r.get("field_results", {}),
            }
            f.write(json.dumps(entry, default=str) + "\n")
    print(f"Details saved to: {output_path}")


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="CheckList-style invariance & directional evaluation for Ora"
    )
    parser.add_argument(
        "--mode", choices=["mlx", "ollama"], default="mlx",
        help="Inference backend (default: mlx)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name/path (default: from lora_config.yaml)"
    )
    parser.add_argument(
        "--adapter-path", type=str, default=None,
        help="Path to LoRA adapter (default: from lora_config.yaml)"
    )
    parser.add_argument(
        "--no-adapter", action="store_true",
        help="Evaluate base model without adapter (baseline)"
    )
    parser.add_argument(
        "--test-file", type=str, default=None,
        help=f"Path to checklist JSONL (default: {CHECKLIST_PATH})"
    )
    parser.add_argument(
        "--test-type", choices=["invariance", "directional"], default=None,
        help="Run only this test type (default: all)"
    )
    parser.add_argument(
        "--category", type=str, default=None,
        help="Run only this category (tool_calls, device_commands, conversation)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save results JSON"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show test summary without running inference"
    )

    args = parser.parse_args()

    # Load config
    config = load_lora_config()

    # Load tests
    test_path = Path(args.test_file) if args.test_file else CHECKLIST_PATH
    if not test_path.exists():
        print(f"ERROR: Checklist test file not found: {test_path}")
        sys.exit(1)

    tests = load_checklist_tests(test_path)

    # Filter by test type / category
    if args.test_type:
        tests = [t for t in tests if t["test_type"] == args.test_type]
    if args.category:
        tests = [t for t in tests if t["category"] == args.category]

    if not tests:
        print("ERROR: No tests match the given filters.")
        sys.exit(1)

    # Resolve model / adapter
    model_name = args.model or config.get(
        "model", "mlx-community/Qwen2.5-3B-Instruct-4bit"
    )

    if args.no_adapter:
        adapter_path = None
    elif args.adapter_path:
        adapter_path = args.adapter_path
    else:
        adapter_path = config.get(
            "adapter_path",
            str(TRAINING_DIR / "adapters"),
        )

    output_path = (
        Path(args.output) if args.output
        else TRAINING_DIR / "eval" / "checklist_results.json"
    )
    details_path = output_path.with_name("checklist_details.jsonl")

    # Summary
    inv_count = sum(1 for t in tests if t["test_type"] == "invariance")
    dir_count = sum(1 for t in tests if t["test_type"] == "directional")
    cats = defaultdict(int)
    for t in tests:
        cats[t["category"]] += 1

    print("=" * 74)
    print("Ora CheckList Evaluation")
    print("=" * 74)
    print(f"  Mode:           {args.mode}")
    print(f"  Model:          {model_name}")
    print(f"  Adapter:        {adapter_path or '(none - baseline)'}")
    print(f"  Test file:      {test_path}")
    print(f"  Total tests:    {len(tests)}")
    print(f"    Invariance:   {inv_count}")
    print(f"    Directional:  {dir_count}")
    for cat, count in sorted(cats.items()):
        print(f"    {cat}: {count}")
    print(f"  Output:         {output_path}")
    print("=" * 74)

    if args.dry_run:
        print("\n[DRY RUN] Would evaluate the above configuration.")
        print("\nSample tests:")
        for t in tests[:8]:
            print(f"  [{t['test_type'][:3].upper()}] {t['test_id']}: "
                  f"{t['description'][:55]}")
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
    print(f"\nRunning checklist evaluation ({len(tests)} tests, "
          f"{len(tests) * 2} inferences)...")
    try:
        results = run_checklist(tests, infer_fn, args)
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted.")
        sys.exit(130)

    # Print and save
    print_results(results)
    save_results(results, output_path)
    save_details(results, details_path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Test prompt mismatch: condensed (training) prompts vs full production prompts.

Compares the fine-tuned Ora model's behavior when given the condensed prompts
it was trained on versus the full production prompts used in the real system.
This identifies whether the model degrades when deployed with longer, more
detailed system prompts.

Usage:
    source training/.venv/bin/activate
    python scripts/test_prompt_mismatch.py
"""

import json
import re
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
ORA_PROMPTS = TRAINING_DIR.parent / "ora" / "backend" / "prompts"

# ── Model config ────────────────────────────────────────────────────────────

MODEL_NAME = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ADAPTER_PATH = str(TRAINING_DIR / "adapters")

# ── Test cases ──────────────────────────────────────────────────────────────

TOOL_INPUTS = [
    "Set a timer for 5 minutes",
    "What's 238 times 259",
    "Set an alarm for 7:30 AM",
    "Convert 100 kilometers to miles",
    "What timers do I have?",
    "Cancel all my alarms",
    "What tools do you have?",
    "Set a timer",
    "What's the weather",
    "Wake me up at 6",
]

DEVICE_INPUTS = [
    "Turn on the living room lights",
    "Lock the front door",
    "Set the thermostat to 72",
    "Turn off everything in the bedroom",
    "Set the TV volume to 50",
    "Open the garage door",
    "Turn on the bedroom fan and set speed to 3",
    "Set the oven temperature to 180",
    "Turn off the lights",
    "Unlock the front door",
]

CONVERSATION_INPUTS = [
    "Hello Ora",
    "What's the capital of France?",
    "Tell me a joke",
    "Thanks, bye!",
    "Stop",
    "Never mind",
    "How does a car engine work?",
    "What's your name?",
    "I'm bored",
    "No thanks",
]


# ── Prompt loading ──────────────────────────────────────────────────────────


def load_condensed_prompts() -> dict:
    """Load the condensed (training) prompts."""
    prompts = {}
    for name in ("tool_system_condensed", "agentic_system_condensed",
                 "conversation_system_condensed"):
        path = TRAINING_DIR / "prompts" / f"{name}.txt"
        prompts[name] = path.read_text()
    return prompts


def load_production_prompts() -> dict:
    """Load and fill the full production prompts with placeholder values."""
    # Read placeholder fill values
    tools_text = (ORA_PROMPTS / "actions.txt").read_text()
    devices_text = (ORA_PROMPTS / "devices.txt").read_text()

    prompts = {}

    # Tool system prompt: has {tools} and {context}
    raw = (ORA_PROMPTS / "tool_system.txt").read_text()
    prompts["tool_system_production"] = raw.format(tools=tools_text, context="")

    # Agentic system prompt: has {devices} and {context}
    raw = (ORA_PROMPTS / "agentic_system.txt").read_text()
    prompts["agentic_system_production"] = raw.format(devices=devices_text, context="")

    # Conversation system prompt: has {context}
    raw = (ORA_PROMPTS / "conversation_system.txt").read_text()
    prompts["conversation_system_production"] = raw.format(context="")

    return prompts


# ── Inference ───────────────────────────────────────────────────────────────

_model_cache = {}


def get_model():
    """Load and cache the model + tokenizer."""
    if "model" not in _model_cache:
        from mlx_lm import load
        print(f"Loading model: {MODEL_NAME}")
        print(f"Loading adapter: {ADAPTER_PATH}")
        model, tokenizer = load(MODEL_NAME, adapter_path=ADAPTER_PATH)
        _model_cache["model"] = model
        _model_cache["tokenizer"] = tokenizer
    return _model_cache["model"], _model_cache["tokenizer"]


def run_inference(system_prompt: str, user_input: str,
                  max_tokens: int = 512) -> str:
    """Run inference with the fine-tuned model."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = get_model()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
    )

    sampler = make_sampler(temp=0.0)
    response = generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    return response.strip()


# ── JSON parsing ────────────────────────────────────────────────────────────


def parse_json(text: str):
    """Try to parse JSON from model output. Returns (dict|None, bool)."""
    cleaned = text.strip()
    # Strip markdown code blocks
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines[1:] if not l.strip().startswith("```")]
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


def detect_category(parsed: dict) -> str | None:
    """Detect which category the parsed output belongs to."""
    if parsed is None:
        return None
    if "tool" in parsed:
        return "tool_calls"
    if "actions" in parsed:
        return "device_commands"
    if "say" in parsed:
        return "conversation"
    return "unknown"


# ── Main test logic ─────────────────────────────────────────────────────────


def run_test_pair(category: str, user_input: str,
                  condensed_prompt: str, production_prompt: str,
                  max_tokens: int) -> dict:
    """Run a single test with both prompt types and compare."""
    # Condensed prompt
    t0 = time.time()
    cond_raw = run_inference(condensed_prompt, user_input, max_tokens)
    cond_time = time.time() - t0
    cond_parsed, cond_valid = parse_json(cond_raw)
    cond_category = detect_category(cond_parsed)

    # Production prompt
    t0 = time.time()
    prod_raw = run_inference(production_prompt, user_input, max_tokens)
    prod_time = time.time() - t0
    prod_parsed, prod_valid = parse_json(prod_raw)
    prod_category = detect_category(prod_parsed)

    # Check correctness
    correct_category_cond = (cond_category == category)
    correct_category_prod = (prod_category == category)

    # Structural match: do the outputs agree on key fields?
    outputs_match = False
    if cond_parsed and prod_parsed:
        if category == "tool_calls":
            outputs_match = (
                cond_parsed.get("status") == prod_parsed.get("status") and
                cond_parsed.get("tool") == prod_parsed.get("tool")
            )
        elif category == "device_commands":
            # Compare action devices/properties
            cond_actions = cond_parsed.get("actions", [])
            prod_actions = prod_parsed.get("actions", [])
            cond_devs = {(a.get("device"), a.get("property")) for a in cond_actions if isinstance(a, dict)}
            prod_devs = {(a.get("device"), a.get("property")) for a in prod_actions if isinstance(a, dict)}
            outputs_match = (
                cond_parsed.get("status") == prod_parsed.get("status") and
                cond_devs == prod_devs
            )
        elif category == "conversation":
            outputs_match = (
                cond_parsed.get("continue_conversation") == prod_parsed.get("continue_conversation") and
                cond_parsed.get("cancelled") == prod_parsed.get("cancelled")
            )

    return {
        "category": category,
        "user_input": user_input,
        "condensed": {
            "raw": cond_raw,
            "parsed": cond_parsed,
            "json_valid": cond_valid,
            "correct_category": correct_category_cond,
            "time_s": round(cond_time, 2),
        },
        "production": {
            "raw": prod_raw,
            "parsed": prod_parsed,
            "json_valid": prod_valid,
            "correct_category": correct_category_prod,
            "time_s": round(prod_time, 2),
        },
        "outputs_match": outputs_match,
    }


def print_comparison_table(results: list):
    """Print a formatted comparison table."""
    print("\n" + "=" * 120)
    print("PROMPT MISMATCH TEST RESULTS")
    print("=" * 120)

    current_cat = None
    for r in results:
        if r["category"] != current_cat:
            current_cat = r["category"]
            print(f"\n{'─' * 120}")
            print(f"  CATEGORY: {current_cat.upper()}")
            print(f"{'─' * 120}")
            print(f"  {'Input':<45} {'Cond JSON':>9} {'Prod JSON':>9} {'Cond Cat':>9} {'Prod Cat':>9} {'Match':>6}")
            print(f"  {'─'*45} {'─'*9} {'─'*9} {'─'*9} {'─'*9} {'─'*6}")

        cond = r["condensed"]
        prod = r["production"]
        inp = r["user_input"][:43]
        cj = "OK" if cond["json_valid"] else "FAIL"
        pj = "OK" if prod["json_valid"] else "FAIL"
        cc = "OK" if cond["correct_category"] else "MISS"
        pc = "OK" if prod["correct_category"] else "MISS"
        m = "YES" if r["outputs_match"] else "NO"

        print(f"  {inp:<45} {cj:>9} {pj:>9} {cc:>9} {pc:>9} {m:>6}")

        # Show condensed output summary
        if cond["parsed"]:
            cond_summary = _summarize(cond["parsed"], r["category"])
        else:
            cond_summary = f"(raw: {cond['raw'][:60]})"
        print(f"    COND: {cond_summary}")

        # Show production output summary
        if prod["parsed"]:
            prod_summary = _summarize(prod["parsed"], r["category"])
        else:
            prod_summary = f"(raw: {prod['raw'][:60]})"
        print(f"    PROD: {prod_summary}")

        # Highlight differences
        if not r["outputs_match"] and cond["parsed"] and prod["parsed"]:
            diffs = _find_diffs(cond["parsed"], prod["parsed"])
            if diffs:
                print(f"    DIFF: {diffs}")
        print()


def _summarize(parsed: dict, category: str) -> str:
    """Create a one-line summary of parsed output."""
    if category == "tool_calls":
        tool = parsed.get("tool", "?")
        status = parsed.get("status", "?")
        params = parsed.get("params", {})
        return f"status={status} tool={tool} params={json.dumps(params)}"
    elif category == "device_commands":
        status = parsed.get("status", "?")
        actions = parsed.get("actions", [])
        action_strs = []
        for a in actions[:3]:
            if isinstance(a, dict):
                action_strs.append(f"{a.get('device','?')}.{a.get('property','?')}={a.get('value','?')}")
        return f"status={status} actions=[{', '.join(action_strs)}]"
    elif category == "conversation":
        say = parsed.get("say", "")
        cont = parsed.get("continue_conversation", "?")
        cancel = parsed.get("cancelled", "?")
        say_preview = say[:50] + "..." if len(say) > 50 else say
        return f"cont={cont} cancel={cancel} say=\"{say_preview}\""
    return json.dumps(parsed)[:80]


def _find_diffs(a: dict, b: dict) -> str:
    """Find key differences between two parsed outputs."""
    diffs = []
    all_keys = set(list(a.keys()) + list(b.keys()))
    for k in sorted(all_keys):
        av = a.get(k)
        bv = b.get(k)
        if av != bv:
            # Summarize the difference
            if k == "say":
                diffs.append(f"say differs")
            elif k == "actions":
                diffs.append(f"actions differ (cond={len(av or [])} vs prod={len(bv or [])})")
            else:
                diffs.append(f"{k}: {av!r} vs {bv!r}")
    return "; ".join(diffs[:5])


def print_summary(results: list):
    """Print aggregate summary statistics."""
    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)

    categories = ["tool_calls", "device_commands", "conversation"]

    for cat in categories:
        cat_results = [r for r in results if r["category"] == cat]
        n = len(cat_results)
        if n == 0:
            continue

        cond_json = sum(1 for r in cat_results if r["condensed"]["json_valid"])
        prod_json = sum(1 for r in cat_results if r["production"]["json_valid"])
        cond_cat = sum(1 for r in cat_results if r["condensed"]["correct_category"])
        prod_cat = sum(1 for r in cat_results if r["production"]["correct_category"])
        match = sum(1 for r in cat_results if r["outputs_match"])

        cond_times = [r["condensed"]["time_s"] for r in cat_results]
        prod_times = [r["production"]["time_s"] for r in cat_results]

        print(f"\n  {cat.upper()} ({n} examples)")
        print(f"  {'Metric':<30} {'Condensed':>12} {'Production':>12} {'Delta':>8}")
        print(f"  {'─'*30} {'─'*12} {'─'*12} {'─'*8}")
        print(f"  {'JSON valid':<30} {cond_json:>5}/{n:<4} ({cond_json/n*100:4.0f}%) {prod_json:>5}/{n:<4} ({prod_json/n*100:4.0f}%) {(prod_json-cond_json):>+4d}")
        print(f"  {'Correct category':<30} {cond_cat:>5}/{n:<4} ({cond_cat/n*100:4.0f}%) {prod_cat:>5}/{n:<4} ({prod_cat/n*100:4.0f}%) {(prod_cat-cond_cat):>+4d}")
        print(f"  {'Outputs match':<30} {match:>5}/{n:<4} ({match/n*100:4.0f}%)")
        print(f"  {'Avg inference time':<30} {sum(cond_times)/n:>10.2f}s {sum(prod_times)/n:>10.2f}s")

    # Overall totals
    total = len(results)
    total_cond_json = sum(1 for r in results if r["condensed"]["json_valid"])
    total_prod_json = sum(1 for r in results if r["production"]["json_valid"])
    total_cond_cat = sum(1 for r in results if r["condensed"]["correct_category"])
    total_prod_cat = sum(1 for r in results if r["production"]["correct_category"])
    total_match = sum(1 for r in results if r["outputs_match"])

    print(f"\n  {'─' * 66}")
    print(f"  OVERALL ({total} examples)")
    print(f"  {'Metric':<30} {'Condensed':>12} {'Production':>12} {'Delta':>8}")
    print(f"  {'─'*30} {'─'*12} {'─'*12} {'─'*8}")
    print(f"  {'JSON valid':<30} {total_cond_json:>5}/{total:<4} ({total_cond_json/total*100:4.0f}%) {total_prod_json:>5}/{total:<4} ({total_prod_json/total*100:4.0f}%) {(total_prod_json-total_cond_json):>+4d}")
    print(f"  {'Correct category':<30} {total_cond_cat:>5}/{total:<4} ({total_cond_cat/total*100:4.0f}%) {total_prod_cat:>5}/{total:<4} ({total_prod_cat/total*100:4.0f}%) {(total_prod_cat-total_cond_cat):>+4d}")
    print(f"  {'Outputs match':<30} {total_match:>5}/{total:<4} ({total_match/total*100:4.0f}%)")

    # Verdict
    print(f"\n  {'─' * 66}")
    if total_prod_json >= total_cond_json - 2 and total_prod_cat >= total_cond_cat - 2:
        print("  VERDICT: LOW MISMATCH RISK - Production prompts perform comparably.")
    elif total_prod_json >= total_cond_json - 5 and total_prod_cat >= total_cond_cat - 5:
        print("  VERDICT: MODERATE MISMATCH RISK - Some degradation with production prompts.")
    else:
        print("  VERDICT: HIGH MISMATCH RISK - Significant degradation with production prompts.")
    print("=" * 120)


def save_results(results: list, output_path: Path):
    """Save full results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build serializable output
    total = len(results)
    summary = {
        "total": total,
        "condensed_json_valid": sum(1 for r in results if r["condensed"]["json_valid"]),
        "production_json_valid": sum(1 for r in results if r["production"]["json_valid"]),
        "condensed_correct_category": sum(1 for r in results if r["condensed"]["correct_category"]),
        "production_correct_category": sum(1 for r in results if r["production"]["correct_category"]),
        "outputs_match": sum(1 for r in results if r["outputs_match"]),
    }
    summary["condensed_json_valid_pct"] = summary["condensed_json_valid"] / total * 100
    summary["production_json_valid_pct"] = summary["production_json_valid"] / total * 100
    summary["condensed_correct_category_pct"] = summary["condensed_correct_category"] / total * 100
    summary["production_correct_category_pct"] = summary["production_correct_category"] / total * 100
    summary["outputs_match_pct"] = summary["outputs_match"] / total * 100

    # Per-category breakdown
    by_category = {}
    for cat in ("tool_calls", "device_commands", "conversation"):
        cat_results = [r for r in results if r["category"] == cat]
        n = len(cat_results)
        if n == 0:
            continue
        by_category[cat] = {
            "total": n,
            "condensed_json_valid": sum(1 for r in cat_results if r["condensed"]["json_valid"]),
            "production_json_valid": sum(1 for r in cat_results if r["production"]["json_valid"]),
            "condensed_correct_category": sum(1 for r in cat_results if r["condensed"]["correct_category"]),
            "production_correct_category": sum(1 for r in cat_results if r["production"]["correct_category"]),
            "outputs_match": sum(1 for r in cat_results if r["outputs_match"]),
        }

    output = {
        "summary": summary,
        "by_category": by_category,
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nFull results saved to: {output_path}")


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    print("=" * 120)
    print("PROMPT MISMATCH TEST")
    print("Comparing fine-tuned model behavior: CONDENSED (training) vs FULL PRODUCTION prompts")
    print("=" * 120)

    # Load prompts
    print("\nLoading prompts...")
    condensed = load_condensed_prompts()
    production = load_production_prompts()

    print(f"  Condensed tool prompt:         {len(condensed['tool_system_condensed']):>5} chars")
    print(f"  Production tool prompt:        {len(production['tool_system_production']):>5} chars")
    print(f"  Condensed agentic prompt:      {len(condensed['agentic_system_condensed']):>5} chars")
    print(f"  Production agentic prompt:     {len(production['agentic_system_production']):>5} chars")
    print(f"  Condensed conversation prompt: {len(condensed['conversation_system_condensed']):>5} chars")
    print(f"  Production conversation prompt:{len(production['conversation_system_production']):>5} chars")

    # Load model
    print(f"\nModel: {MODEL_NAME}")
    print(f"Adapter: {ADAPTER_PATH}")
    get_model()  # Pre-load

    # Mapping: category -> (condensed_prompt, production_prompt, max_tokens)
    prompt_map = {
        "tool_calls": (
            condensed["tool_system_condensed"],
            production["tool_system_production"],
            200,
        ),
        "device_commands": (
            condensed["agentic_system_condensed"],
            production["agentic_system_production"],
            256,
        ),
        "conversation": (
            condensed["conversation_system_condensed"],
            production["conversation_system_production"],
            512,
        ),
    }

    test_cases = [
        ("tool_calls", TOOL_INPUTS),
        ("device_commands", DEVICE_INPUTS),
        ("conversation", CONVERSATION_INPUTS),
    ]

    # Run all tests
    all_results = []
    total_tests = sum(len(inputs) for _, inputs in test_cases)
    test_num = 0

    for category, inputs in test_cases:
        cond_prompt, prod_prompt, max_tokens = prompt_map[category]
        print(f"\n{'─' * 80}")
        print(f"Testing {category} ({len(inputs)} examples)...")
        print(f"{'─' * 80}")

        for user_input in inputs:
            test_num += 1
            print(f"  [{test_num:2d}/{total_tests}] {user_input[:60]}...", end=" ", flush=True)

            result = run_test_pair(
                category, user_input,
                cond_prompt, prod_prompt, max_tokens,
            )
            all_results.append(result)

            cj = "OK" if result["condensed"]["json_valid"] else "FAIL"
            pj = "OK" if result["production"]["json_valid"] else "FAIL"
            m = "MATCH" if result["outputs_match"] else "DIFF"
            ct = result["condensed"]["time_s"]
            pt = result["production"]["time_s"]
            print(f"cond={cj} prod={pj} {m} ({ct:.1f}s + {pt:.1f}s)")

    # Print comparison table
    print_comparison_table(all_results)

    # Print summary
    print_summary(all_results)

    # Save results
    output_path = TRAINING_DIR / "eval" / "prompt_mismatch_results.json"
    save_results(all_results, output_path)


if __name__ == "__main__":
    main()

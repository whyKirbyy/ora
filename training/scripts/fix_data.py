#!/usr/bin/env python3
"""Fix data quality issues in verified training examples.

Applies 7 targeted fixes to the verified/ JSONL files:
  1. Expand all_lights → individual light device actions
  2. Fix contradictory status (batch_030 line 20)
  3. Fix phantom scope param (batch_005 line 10)
  4. Fix fan speed range errors (3 examples)
  5. Add missing options key (2 examples)
  6. Fix dropped actions (batch_041 line 7)
  7. Normalize JSON key presence across all examples

Usage:
    python scripts/fix_data.py
    python scripts/fix_data.py --dry-run
    python scripts/fix_data.py --verbose
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
VERIFIED_DIR = TRAINING_DIR / "verified"

# ── Device definitions (from condensed prompt) ──────────────────────────────

ALL_LIGHT_DEVICES = [
    "living_room_lights",
    "bedroom_lights",
    "kitchen_lights",
    "bathroom_lights",
    "hallway_lights",
]

# Only these lights support the "color" property
COLOR_CAPABLE_LIGHTS = {"living_room_lights", "bedroom_lights"}

# Correct fan speed range
FAN_SPEED_RANGE = "1 and 5"

# Wrong fan speed patterns to fix
FAN_SPEED_WRONG_PATTERNS = [
    (r"between 0 and 3", f"between {FAN_SPEED_RANGE}"),
    (r"between 1 \(low\) and 3 \(high\)", f"between {FAN_SPEED_RANGE}"),
    (r"between 1 and 3", f"between {FAN_SPEED_RANGE}"),
    (r"between 0 and 5", f"between {FAN_SPEED_RANGE}"),
    (r"between 1 and 10", f"between {FAN_SPEED_RANGE}"),
]

# ── Tool-calls schema keys (always present) ─────────────────────────────────
TOOL_CALL_KEYS = ["status", "tool", "params", "missing", "question", "speak", "options"]

# ── Device-commands schema keys (always present) ────────────────────────────
DEVICE_CMD_KEYS = ["status", "actions", "missing", "question"]

# ── Conversation schema keys (already consistent, listed for reference) ─────
CONVERSATION_KEYS = ["say", "question", "continue_conversation", "cancelled"]


# ═══════════════════════════════════════════════════════════════════════════════
# Fix functions
# ═══════════════════════════════════════════════════════════════════════════════


def detect_output_format(output: dict) -> str:
    """Detect which schema an expected_output uses: tool, device, or conversation."""
    if "say" in output:
        return "conversation"
    elif "tool" in output:
        return "tool"
    elif "actions" in output:
        return "device"
    elif "speak" in output or "options" in output:
        return "tool"
    return "unknown"


def fix_expand_all_lights(example: dict) -> Tuple[dict, List[str]]:
    """Fix 1: Expand all_lights into individual light device actions.

    Each all_lights power action → 5 individual light device power actions.
    Each all_lights color action → 2 individual actions (color-capable lights only).
    """
    changes = []
    output = example.get("expected_output", {})
    actions = output.get("actions", [])

    if not actions:
        return example, changes

    has_all_lights = any(
        a.get("device") == "all_lights" for a in actions if isinstance(a, dict)
    )
    if not has_all_lights:
        return example, changes

    new_actions = []
    for action in actions:
        if not isinstance(action, dict):
            new_actions.append(action)
            continue

        if action.get("device") != "all_lights":
            new_actions.append(action)
            continue

        prop = action.get("property")
        value = action.get("value")

        if prop == "color":
            # Only color-capable lights get color actions
            for device in ALL_LIGHT_DEVICES:
                if device in COLOR_CAPABLE_LIGHTS:
                    new_actions.append({
                        "device": device,
                        "property": prop,
                        "value": value,
                    })
            changes.append(
                f"Expanded all_lights color → {len(COLOR_CAPABLE_LIGHTS)} "
                f"color-capable devices"
            )
        else:
            # All lights get power/brightness actions
            for device in ALL_LIGHT_DEVICES:
                new_actions.append({
                    "device": device,
                    "property": prop,
                    "value": value,
                })
            changes.append(
                f"Expanded all_lights {prop} → {len(ALL_LIGHT_DEVICES)} devices"
            )

    example = copy.deepcopy(example)
    example["expected_output"]["actions"] = new_actions

    # After expansion, if all values are non-null, status should be "complete"
    all_have_values = all(
        a.get("value") is not None for a in new_actions if isinstance(a, dict)
    )
    if all_have_values and output.get("status") == "error":
        example["expected_output"]["status"] = "complete"
        changes.append("Fixed status: error → complete (all expanded actions valid)")

    return example, changes


def fix_contradictory_status(example: dict, filename: str, line_num: int) -> Tuple[dict, List[str]]:
    """Fix 2: Fix contradictory status for all_lights + color (batch_030 line 20).

    The request "Turn on all the lights to red" should be status=complete,
    not error, because the expanded actions are all valid.
    """
    changes = []

    # This fix is targeted — only apply to the specific contradictory example
    if filename != "batch_030.jsonl" or line_num != 20:
        return example, changes

    output = example.get("expected_output", {})
    if output.get("status") == "error":
        example = copy.deepcopy(example)
        example["expected_output"]["status"] = "complete"
        changes.append("Fix 2: status error → complete (contradictory with batch_034)")

    return example, changes


def fix_phantom_scope(example: dict, filename: str, line_num: int) -> Tuple[dict, List[str]]:
    """Fix 3: Replace scope: 'all_timers' with target_type + cancel_all.

    batch_005 line 10 uses {"scope": "all_timers"} instead of the correct
    {"target_type": "timer", "cancel_all": true}.
    """
    changes = []

    output = example.get("expected_output", {})
    params = output.get("params", {})

    if "scope" not in params:
        return example, changes

    example = copy.deepcopy(example)
    new_params = {}
    for k, v in params.items():
        if k == "scope":
            # Map scope values to target_type + cancel_all
            if v == "all_timers":
                new_params["target_type"] = "timer"
                new_params["cancel_all"] = True
            elif v == "all_alarms":
                new_params["target_type"] = "alarm"
                new_params["cancel_all"] = True
            else:
                # Unknown scope value — keep as-is for manual review
                new_params[k] = v
                continue
            changes.append(f"Fix 3: scope='{v}' → target_type+cancel_all")
        else:
            new_params[k] = v

    example["expected_output"]["params"] = new_params
    return example, changes


def fix_fan_speed_ranges(example: dict) -> Tuple[dict, List[str]]:
    """Fix 4: Correct fan speed range in error messages.

    The condensed prompt says speed: 1-5. Fix any error messages citing
    wrong ranges (0-3, 1-3, 0-5, etc.).
    """
    changes = []
    output = example.get("expected_output", {})
    question = output.get("question", "")

    if not question or not isinstance(question, str):
        return example, changes

    # Only apply to fan-speed-related questions
    if "speed" not in question.lower() and "fan" not in question.lower():
        return example, changes

    new_question = question
    for pattern, replacement in FAN_SPEED_WRONG_PATTERNS:
        new_question, count = re.subn(pattern, replacement, new_question)
        if count > 0:
            changes.append(f"Fix 4: Fan speed range '{pattern}' → '{replacement}'")

    if new_question != question:
        example = copy.deepcopy(example)
        example["expected_output"]["question"] = new_question

    return example, changes


def fix_missing_options(example: dict, filename: str, line_num: int) -> Tuple[dict, List[str]]:
    """Fix 5: Add missing options key to needs_confirmation examples."""
    changes = []
    output = example.get("expected_output", {})

    if output.get("status") != "needs_confirmation":
        return example, changes

    if output.get("options") is not None:
        return example, changes

    example = copy.deepcopy(example)

    # Determine appropriate options based on context
    user_input = example.get("user_input", "").lower()
    tool = output.get("tool", "")

    if tool == "alarm":
        # AM/PM ambiguity — extract the time and offer both
        time_str = output.get("params", {}).get("time", "")
        if time_str:
            # Parse HH:MM and offer AM/PM
            try:
                hour = int(time_str.split(":")[0])
                minute = time_str.split(":")[1] if ":" in time_str else "00"
                am_time = f"{hour:02d}:{minute}"
                pm_hour = hour + 12 if hour < 12 else hour
                pm_time = f"{pm_hour:02d}:{minute}"
                example["expected_output"]["options"] = [am_time, pm_time]
                changes.append(f"Fix 5: Added options [{am_time}, {pm_time}]")
            except (ValueError, IndexError):
                example["expected_output"]["options"] = None
    elif tool == "cancel_scheduled":
        # Confirmation for cancel-all
        example["expected_output"]["options"] = ["yes", "no"]
        changes.append("Fix 5: Added options [yes, no]")
    else:
        # Generic confirmation
        example["expected_output"]["options"] = ["yes", "no"]
        changes.append("Fix 5: Added options [yes, no]")

    return example, changes


def fix_dropped_actions(example: dict, filename: str, line_num: int) -> Tuple[dict, List[str]]:
    """Fix 6: Fix dropped actions for hallway lights + unsupported color.

    batch_041 line 7: "Turn on the hallway lights and set them to blue"
    hallway_lights doesn't support color, but the power action IS valid.
    Complete the valid action and inform about the limitation.
    """
    changes = []

    if filename != "batch_041.jsonl" or line_num != 7:
        return example, changes

    # Idempotency: check if already fixed
    output = example.get("expected_output", {})
    actions = output.get("actions", [])
    if (output.get("status") == "complete"
            and len(actions) == 1
            and actions[0].get("device") == "hallway_lights"
            and actions[0].get("property") == "power"):
        return example, changes

    example = copy.deepcopy(example)
    example["expected_output"] = {
        "status": "complete",
        "actions": [
            {"device": "hallway_lights", "property": "power", "value": "on"}
        ],
        "missing": None,
        "question": (
            "I've turned on the hallway lights, but they don't support "
            "color changes. Would you like to change the color of a "
            "different light?"
        ),
    }
    changes.append(
        "Fix 6: Added power action, set complete, added question about "
        "unsupported color"
    )

    return example, changes


def fix_batch_037_hallway_error(example: dict, filename: str, line_num: int) -> Tuple[dict, List[str]]:
    """Fix batch_037 line 4: 'Make the hallway lights red' — pure error.

    This is a pure error (no valid action since the user only asked for color
    on a device that doesn't support it). Actions should be empty and the
    question should explain the limitation.
    """
    changes = []

    if filename != "batch_037.jsonl" or line_num != 4:
        return example, changes

    output = example.get("expected_output", {})
    expected_question = (
        "Hallway lights don't support color changes. Only living room "
        "and bedroom lights support colors. Would you like to change "
        "one of those instead?"
    )

    # Idempotency: check if already fully fixed
    if (output.get("actions") == []
            and output.get("question") == expected_question):
        return example, changes

    example = copy.deepcopy(example)
    example["expected_output"]["actions"] = []
    example["expected_output"]["question"] = expected_question
    example["expected_output"]["missing"] = None
    changes.append("Fix: hallway error — cleared invalid actions, added question")

    return example, changes


def normalize_keys(example: dict) -> Tuple[dict, List[str]]:
    """Fix 7: Normalize JSON key presence across all examples.

    - tool_calls format: always include all 7 keys
    - device_commands format: always include all 4 keys
    - conversation: already consistent (no change)
    """
    changes = []
    output = example.get("expected_output", {})
    fmt = detect_output_format(output)

    if fmt == "tool":
        target_keys = TOOL_CALL_KEYS
    elif fmt == "device":
        target_keys = DEVICE_CMD_KEYS
    elif fmt == "conversation":
        # Already consistent — verify but don't change
        return example, changes
    else:
        return example, changes

    missing_keys = [k for k in target_keys if k not in output]

    if not missing_keys:
        return example, changes

    example = copy.deepcopy(example)
    for key in missing_keys:
        if key == "actions":
            example["expected_output"][key] = []
        elif key == "params":
            example["expected_output"][key] = {}
        else:
            example["expected_output"][key] = None

    # Reorder keys to match target order
    reordered = {}
    for key in target_keys:
        reordered[key] = example["expected_output"].get(key)
    # Preserve any extra keys not in the target list
    for key in example["expected_output"]:
        if key not in reordered:
            reordered[key] = example["expected_output"][key]
    example["expected_output"] = reordered

    changes.append(f"Fix 7: Added missing keys: {missing_keys}")

    return example, changes


# ═══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════


def process_file(filepath: Path, dry_run: bool = False, verbose: bool = False) -> Dict[str, Any]:
    """Process a single verified JSONL file, applying all fixes.

    Returns a summary dict with counts of changes made.
    """
    filename = filepath.name
    lines = []
    with open(filepath, "r") as f:
        lines = f.readlines()

    results = {
        "file": filename,
        "total_lines": len(lines),
        "lines_changed": 0,
        "fix_counts": {f"fix_{i}": 0 for i in range(1, 8)},
        "all_changes": [],
    }

    new_lines = []
    for line_num_0, raw_line in enumerate(lines):
        line_num = line_num_0 + 1  # 1-indexed
        stripped = raw_line.strip()
        if not stripped:
            new_lines.append(raw_line)
            continue

        try:
            example = json.loads(stripped)
        except json.JSONDecodeError:
            new_lines.append(raw_line)
            continue

        all_changes = []

        # Apply fixes in order. Each fix returns (possibly modified example, changes list).
        # Fix 2 (contradictory status) must come BEFORE Fix 1 (all_lights expansion)
        # so the status is corrected before expansion happens.
        example, ch = fix_contradictory_status(example, filename, line_num)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_2"] += 1

        # Fix 1: Expand all_lights
        example, ch = fix_expand_all_lights(example)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_1"] += 1

        # Fix 3: Phantom scope param
        example, ch = fix_phantom_scope(example, filename, line_num)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_3"] += 1

        # Fix 4: Fan speed ranges
        example, ch = fix_fan_speed_ranges(example)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_4"] += 1

        # Fix 5: Missing options
        example, ch = fix_missing_options(example, filename, line_num)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_5"] += 1

        # Fix 6: Dropped actions (batch_041 line 7)
        example, ch = fix_dropped_actions(example, filename, line_num)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_6"] += 1

        # Fix batch_037 line 4 (hallway error question)
        example, ch = fix_batch_037_hallway_error(example, filename, line_num)
        if ch:
            all_changes.extend(ch)

        # Fix 7: Normalize keys (always last — after all content fixes)
        example, ch = normalize_keys(example)
        if ch:
            all_changes.extend(ch)
            results["fix_counts"]["fix_7"] += 1

        if all_changes:
            results["lines_changed"] += 1
            results["all_changes"].append({
                "file": filename,
                "line": line_num,
                "changes": all_changes,
                "user_input": example.get("user_input", "")[:80],
            })
            if verbose:
                print(f"  {filename}:{line_num} — {'; '.join(all_changes)}")

        new_lines.append(json.dumps(example, ensure_ascii=False) + "\n")

    # Write back
    if not dry_run and results["lines_changed"] > 0:
        with open(filepath, "w") as f:
            f.writelines(new_lines)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Fix data quality issues in verified training examples"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report changes without modifying files",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print each individual change",
    )
    args = parser.parse_args()

    if not VERIFIED_DIR.exists():
        print(f"ERROR: Verified directory not found: {VERIFIED_DIR}")
        sys.exit(1)

    files = sorted(VERIFIED_DIR.glob("batch_*.jsonl"))
    if not files:
        print("ERROR: No batch files found in verified/")
        sys.exit(1)

    print("=" * 60)
    if args.dry_run:
        print("DATA QUALITY FIXES — DRY RUN (no files modified)")
    else:
        print("DATA QUALITY FIXES — Applying to verified/")
    print("=" * 60)
    print(f"Found {len(files)} batch files\n")

    total_lines = 0
    total_changed = 0
    total_fix_counts = {f"fix_{i}": 0 for i in range(1, 8)}
    all_change_details = []

    for filepath in files:
        result = process_file(filepath, dry_run=args.dry_run, verbose=args.verbose)
        total_lines += result["total_lines"]
        total_changed += result["lines_changed"]
        for k, v in result["fix_counts"].items():
            total_fix_counts[k] += v
        all_change_details.extend(result["all_changes"])

        if result["lines_changed"] > 0 and not args.verbose:
            print(f"  {result['file']}: {result['lines_changed']} lines fixed")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total lines scanned:  {total_lines}")
    print(f"Total lines changed:  {total_changed}")
    print()
    print("Fix breakdown:")
    fix_labels = {
        "fix_1": "Expand all_lights",
        "fix_2": "Contradictory status",
        "fix_3": "Phantom scope param",
        "fix_4": "Fan speed ranges",
        "fix_5": "Missing options",
        "fix_6": "Dropped actions",
        "fix_7": "Normalize keys",
    }
    for key, label in fix_labels.items():
        count = total_fix_counts[key]
        if count > 0:
            print(f"  {label}: {count} examples")

    if args.dry_run:
        print(f"\nDRY RUN — no files were modified.")
        print("Run without --dry-run to apply changes.")

    return total_changed


if __name__ == "__main__":
    sys.exit(0 if main() >= 0 else 1)

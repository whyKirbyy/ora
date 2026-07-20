#!/usr/bin/env python3
"""Merge v5 augmentation data into final training dataset.

Pipeline:
1. Load v4 base training data (3,961 examples)
2. Remove Dolly factual QA (194 examples)
3. Replace long conversation 'say' fields with trimmed versions (270 examples)
4. Add new data: adversarial, scenes, refusal, response diversity
5. Add augmented variants: function masked, disfluent
6. Perform train/val split on NEW data (90/10), keep v4 val set intact
7. Write final ShareGPT + MLX format files

Usage:
    python scripts/merge_v5_data.py
"""

import json
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent

V4_TRAIN = TRAINING_DIR / "final" / "train.jsonl"
V4_VAL = TRAINING_DIR / "final" / "val.jsonl"
V5_DIR = TRAINING_DIR / "generated_v5"

OUTPUT_TRAIN = TRAINING_DIR / "final" / "train.jsonl"
OUTPUT_VAL = TRAINING_DIR / "final" / "val.jsonl"
OUTPUT_MLX_TRAIN = TRAINING_DIR / "final" / "mlx" / "train.jsonl"
OUTPUT_MLX_VALID = TRAINING_DIR / "final" / "mlx" / "valid.jsonl"
OUTPUT_STATS = TRAINING_DIR / "final" / "stats_v5.json"

# Map from ShareGPT roles to MLX roles
ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file."""
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def get_user_input(ex: dict) -> str:
    """Extract user input from a ShareGPT example."""
    for conv in ex.get("conversations", []):
        if conv.get("from") == "human":
            return conv["value"]
    return ""


def get_system_prompt(ex: dict) -> str:
    """Extract system prompt from a ShareGPT example."""
    for conv in ex.get("conversations", []):
        if conv.get("from") == "system":
            return conv["value"]
    return ""


def example_hash(ex: dict) -> str:
    """Create a dedup hash from system prompt + user input."""
    sys_prompt = get_system_prompt(ex)  # FULL prompt, not truncated
    user = get_user_input(ex)
    return hashlib.md5(f"{sys_prompt}|||{user}".encode()).hexdigest()


def classify_category(ex: dict) -> str:
    """Classify example into tool_calls, device_commands, conversation, or scene."""
    sys_prompt = get_system_prompt(ex)
    gpt_output = ""
    for conv in ex.get("conversations", []):
        if conv.get("from") == "gpt":
            gpt_output = conv["value"]
            break

    if "tool command parser" in sys_prompt.lower():
        return "tool_calls"
    elif "smart home command parser" in sys_prompt.lower():
        # Check if it's a scene
        try:
            parsed = json.loads(gpt_output)
            if parsed.get("scene") and parsed["scene"] != "null":
                return "scene"
        except (json.JSONDecodeError, TypeError):
            pass
        return "device_commands"
    elif "ora" in sys_prompt.lower() or "voice assistant" in sys_prompt.lower():
        return "conversation"
    else:
        return "conversation"  # default


def to_mlx(ex: dict) -> dict:
    """Convert ShareGPT format to MLX format."""
    messages = []
    for conv in ex.get("conversations", []):
        role = ROLE_MAP.get(conv["from"], conv["from"])
        messages.append({"role": role, "content": conv["value"]})
    return {"messages": messages}


def main():
    random.seed(42)

    print("=" * 60)
    print("V5 Data Merge Pipeline")
    print("=" * 60)

    # ── Step 1: Load v4 base (always from backup) ─────────────────
    print("\n1. Loading v4 base data from backups...")
    backup_train = TRAINING_DIR / "final" / "train.jsonl.v4.bak"
    backup_val = TRAINING_DIR / "final" / "val.jsonl.v4.bak"
    v4_train = load_jsonl(backup_train)
    v4_val = load_jsonl(backup_val)
    print(f"   v4 train: {len(v4_train)}, v4 val: {len(v4_val)}")

    # ── Step 2: Remove Dolly factual QA (original 194 + remaining) ─
    print("\n2. Removing Dolly factual QA...")

    # 2a: Remove original 194 Dolly examples
    dolly_removed = load_jsonl(V5_DIR / "dolly_removed.jsonl")
    dolly_inputs = set(get_user_input(ex) for ex in dolly_removed)

    before = len(v4_train)
    v4_train = [ex for ex in v4_train if get_user_input(ex) not in dolly_inputs]
    removed_original = before - len(v4_train)
    print(f"   Removed {removed_original} original Dolly QA examples")

    # 2b: Remove remaining Dolly-style factual QA (from both train and val)
    dolly_remaining_path = V5_DIR / "dolly_remaining_removed.jsonl"
    if dolly_remaining_path.exists():
        dolly_remaining = load_jsonl(dolly_remaining_path)
        dolly_remaining_inputs = set(get_user_input(ex) for ex in dolly_remaining)
        before2 = len(v4_train)
        v4_train = [ex for ex in v4_train if get_user_input(ex) not in dolly_remaining_inputs]
        removed_remaining_train = before2 - len(v4_train)
        before3 = len(v4_val)
        v4_val = [ex for ex in v4_val if get_user_input(ex) not in dolly_remaining_inputs]
        removed_remaining_val = before3 - len(v4_val)
        removed_remaining = removed_remaining_train + removed_remaining_val
        print(f"   Removed {removed_remaining_train} remaining Dolly QA from train")
        print(f"   Removed {removed_remaining_val} remaining Dolly QA from val")
    else:
        removed_remaining = 0
        print(f"   WARNING: {dolly_remaining_path.name} not found, skipping")

    removed = removed_original + removed_remaining

    # ── Step 3: Replace long conversation 'say' fields ───────────
    print("\n3. Replacing long conversation 'say' fields...")
    conv_trimmed = load_jsonl(V5_DIR / "conversation_trimmed.jsonl")
    trimmed_by_input = {}
    for ex in conv_trimmed:
        user = get_user_input(ex)
        trimmed_by_input[user] = ex

    replaced = 0
    for i, ex in enumerate(v4_train):
        user = get_user_input(ex)
        if user in trimmed_by_input:
            v4_train[i] = trimmed_by_input[user]
            replaced += 1
    print(f"   Replaced {replaced} conversation examples with trimmed versions")

    # ── Step 4: Load new data ────────────────────────────────────
    print("\n4. Loading new v5 data...")
    new_data = {}
    new_files = {
        "adversarial": "adversarial_comprehensive.jsonl",
        "scenes": "expanded_scenes.jsonl",
        "refusal": "refusal_data.jsonl",
        "response_diversity": "response_diversity.jsonl",
        "cross_prompt_refusal": "cross_prompt_refusals.jsonl",
    }
    for name, filename in new_files.items():
        path = V5_DIR / filename
        if path.exists():
            new_data[name] = load_jsonl(path)
            print(f"   {name}: {len(new_data[name])} examples")
        else:
            print(f"   WARNING: {filename} not found")
            new_data[name] = []

    # ── Step 5: Load augmented data ──────────────────────────────
    print("\n5. Loading augmented data...")
    aug_files = {
        "function_masked": "function_masked.jsonl",
        "disfluent": "disfluent_augmented.jsonl",
    }
    aug_data = {}
    # Collect all Dolly inputs to filter augmented data too
    all_dolly_inputs = set(dolly_inputs)
    if dolly_remaining_path.exists():
        all_dolly_inputs.update(dolly_remaining_inputs)
    for name, filename in aug_files.items():
        path = V5_DIR / filename
        if path.exists():
            raw = load_jsonl(path)
            # Filter out augmented variants of Dolly examples
            filtered = [
                ex for ex in raw
                if "helpful, concise assistant" not in get_system_prompt(ex).lower()
            ]
            dolly_filtered = len(raw) - len(filtered)
            aug_data[name] = filtered
            msg = f"   {name}: {len(filtered)} examples"
            if dolly_filtered:
                msg += f" ({dolly_filtered} Dolly-prompt variants removed)"
            print(msg)
        else:
            print(f"   WARNING: {filename} not found")
            aug_data[name] = []

    # ── Step 6: Split new data into train/val (90/10) ────────────
    print("\n6. Splitting new data (90/10)...")
    new_train = []
    new_val = []

    for name, examples in new_data.items():
        random.shuffle(examples)
        split_idx = max(1, int(len(examples) * 0.9))
        new_train.extend(examples[:split_idx])
        new_val.extend(examples[split_idx:])
        print(f"   {name}: {split_idx} train + {len(examples) - split_idx} val")

    # Augmented data goes entirely to train (they're variants of existing train data)
    for name, examples in aug_data.items():
        new_train.extend(examples)
        print(f"   {name}: {len(examples)} train (all, augmented)")

    # ── Step 7: Dedup ────────────────────────────────────────────
    print("\n7. Deduplicating...")
    
    # Combine all train data
    all_train = v4_train + new_train
    seen_hashes = set()
    deduped_train = []
    dups = 0
    for ex in all_train:
        h = example_hash(ex)
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped_train.append(ex)
        else:
            dups += 1
    print(f"   Removed {dups} duplicate train examples")

    # Combine val (v4 val + new val), dedup
    all_val = v4_val + new_val
    seen_val = set()
    deduped_val = []
    val_dups = 0
    for ex in all_val:
        h = example_hash(ex)
        if h not in seen_val:
            seen_val.add(h)
            deduped_val.append(ex)
        else:
            val_dups += 1
    print(f"   Removed {val_dups} duplicate val examples")

    # Also remove val examples that appear in train
    train_hashes = set(example_hash(ex) for ex in deduped_train)
    val_before = len(deduped_val)
    deduped_val = [ex for ex in deduped_val if example_hash(ex) not in train_hashes]
    val_leaked = val_before - len(deduped_val)
    if val_leaked:
        print(f"   Removed {val_leaked} val examples that leaked into train")

    # Shuffle
    random.shuffle(deduped_train)
    random.shuffle(deduped_val)

    # ── Step 8: Category stats ───────────────────────────────────
    print("\n8. Category distribution...")
    train_cats = Counter(classify_category(ex) for ex in deduped_train)
    val_cats = Counter(classify_category(ex) for ex in deduped_val)

    print(f"\n   {'Category':20s} {'Train':>7s} {'Val':>7s} {'Total':>7s}")
    print(f"   {'-'*20} {'-'*7} {'-'*7} {'-'*7}")
    all_cats = sorted(set(list(train_cats.keys()) + list(val_cats.keys())))
    for cat in all_cats:
        t = train_cats.get(cat, 0)
        v = val_cats.get(cat, 0)
        print(f"   {cat:20s} {t:7d} {v:7d} {t+v:7d}")
    print(f"   {'TOTAL':20s} {sum(train_cats.values()):7d} {sum(val_cats.values()):7d} {sum(train_cats.values())+sum(val_cats.values()):7d}")

    # ── Step 9: Write outputs ────────────────────────────────────
    print("\n9. Writing output files...")

    # ShareGPT format
    with open(OUTPUT_TRAIN, "w") as f:
        for ex in deduped_train:
            f.write(json.dumps(ex) + "\n")
    print(f"   {OUTPUT_TRAIN}: {len(deduped_train)} examples")

    with open(OUTPUT_VAL, "w") as f:
        for ex in deduped_val:
            f.write(json.dumps(ex) + "\n")
    print(f"   {OUTPUT_VAL}: {len(deduped_val)} examples")

    # MLX format
    OUTPUT_MLX_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_MLX_TRAIN, "w") as f:
        for ex in deduped_train:
            f.write(json.dumps(to_mlx(ex)) + "\n")
    print(f"   {OUTPUT_MLX_TRAIN}: {len(deduped_train)} examples")

    with open(OUTPUT_MLX_VALID, "w") as f:
        for ex in deduped_val:
            f.write(json.dumps(to_mlx(ex)) + "\n")
    print(f"   {OUTPUT_MLX_VALID}: {len(deduped_val)} examples")

    # ── Step 10: Stats ───────────────────────────────────────────
    stats = {
        "version": "v5",
        "v4_base_train": len(v4_train) + removed,
        "dolly_removed_original": removed_original,
        "dolly_removed_remaining": removed_remaining,
        "dolly_removed_total": removed,
        "conversation_trimmed": replaced,
        "new_data_added": {k: len(v) for k, v in new_data.items()},
        "augmented_data_added": {k: len(v) for k, v in aug_data.items()},
        "dedup_removed_train": dups,
        "dedup_removed_val": val_dups,
        "val_train_leak_removed": val_leaked,
        "final_train": len(deduped_train),
        "final_val": len(deduped_val),
        "final_total": len(deduped_train) + len(deduped_val),
        "train_categories": dict(train_cats),
        "val_categories": dict(val_cats),
    }

    with open(OUTPUT_STATS, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"   Stats saved to {OUTPUT_STATS}")

    # ── Summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"V5 MERGE COMPLETE")
    print(f"{'='*60}")
    print(f"  Train: {len(deduped_train)} examples")
    print(f"  Val:   {len(deduped_val)} examples")
    print(f"  Total: {len(deduped_train) + len(deduped_val)} examples")
    print(f"  Change: {len(deduped_train) + len(deduped_val) - 4399:+d} from v4 ({4399})")


if __name__ == "__main__":
    main()

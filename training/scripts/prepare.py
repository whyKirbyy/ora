#!/usr/bin/env python3
"""Prepare verified training data for fine-tuning.

Steps:
1. Load all verified JSONL batches
2. Exact deduplication on user_input
3. Near-deduplication using TF-IDF cosine similarity
4. Format into ChatML conversations with per-category system prompts
5. Stratified 90/10 train/val split
6. Save final JSONL files in both ShareGPT and mlx-lm chat formats

Usage:
    python scripts/prepare.py
    python scripts/prepare.py --sim-threshold 0.93 --val-ratio 0.1
    python scripts/prepare.py --skip-semantic-dedup
    python scripts/prepare.py --dry-run

Output:
    final/train.jsonl  — ShareGPT-formatted training examples
    final/val.jsonl    — ShareGPT-formatted validation examples
    final/stats.json   — Dataset statistics and dedup report
    final/mlx/train.jsonl — mlx-lm chat-formatted training examples
    final/mlx/valid.jsonl — mlx-lm chat-formatted validation examples
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    print("ERROR: numpy and scikit-learn are required.")
    print("Install with: pip install numpy scikit-learn")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml is required. Install with: pip install pyyaml")
    sys.exit(1)


# Paths
SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
CONFIG_PATH = TRAINING_DIR / "config.yaml"


def load_config():
    """Load config.yaml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_system_prompt(config: dict, prompt_key: str) -> str:
    """Load an Ora system prompt file.

    Args:
        config: Loaded config dict.
        prompt_key: One of 'tool_system', 'agentic_system', 'conversation_system'.
    """
    rel_path = config["paths"].get(f"ora_{prompt_key}", "")
    if not rel_path:
        raise FileNotFoundError(f"No path configured for ora_{prompt_key}")

    prompt_path = TRAINING_DIR / rel_path
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r") as f:
        return f.read().strip()


def load_tools_description(config: dict) -> str:
    """Load the tools description to inject into tool_system prompt."""
    # The tool_system.txt has {tools} placeholder — we need the actual tools text.
    # Check if there's a tools file, otherwise return a placeholder.
    actions_path = config["paths"].get("ora_actions", "")
    if actions_path:
        full_path = TRAINING_DIR / actions_path
        if full_path.exists():
            with open(full_path, "r") as f:
                return f.read().strip()
    return ""


def load_devices_description(config: dict) -> str:
    """Load devices.txt for the agentic system prompt."""
    devices_path = config["paths"].get("ora_devices", "")
    if devices_path:
        full_path = TRAINING_DIR / devices_path
        if full_path.exists():
            with open(full_path, "r") as f:
                return f.read().strip()
    return ""


def load_condensed_prompts() -> dict:
    """Load condensed training-specific system prompts.

    These are shorter versions of Ora's production prompts, designed to fit
    within the 2048 max_seq_length used for fine-tuning. They preserve the
    JSON schema, tool/device names, and key rules but strip verbose examples
    and explanatory text.

    At inference time, Ora still uses the full production prompts.
    """
    prompts_dir = TRAINING_DIR / "prompts"
    result = {}

    files = {
        "tool": "tool_system_condensed.txt",
        "device": "agentic_system_condensed.txt",
        "conversation": "conversation_system_condensed.txt",
    }

    for key, filename in files.items():
        path = prompts_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Condensed prompt not found: {path}\n"
                f"Create training/prompts/{filename} first."
            )
        with open(path, "r") as f:
            result[key] = f.read().strip()

    # General data prompt — simple instruction-following system prompt.
    # This is used for Dolly/general data mixed in as a regularizer.
    result["general"] = (
        "You are a helpful, concise assistant. Answer the user's question "
        "directly and briefly. Respond in JSON format with these keys: "
        '"say" (your answer), "question" (follow-up question or null), '
        '"continue_conversation" (boolean), "cancelled" (boolean, always false).'
    )

    return result


# ── Step 1: Load all verified examples ──────────────────────────────────────


def load_verified_examples() -> list:
    """Load all verified JSONL batches and return a list of examples."""
    verified_dir = TRAINING_DIR / "verified"
    files = sorted(glob.glob(str(verified_dir / "batch_*.jsonl")))

    if not files:
        print("ERROR: No verified batch files found in verified/")
        sys.exit(1)

    examples = []
    for path in files:
        with open(path, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    # Ensure required fields
                    if "user_input" not in obj or "expected_output" not in obj:
                        continue
                    # Track source for debugging
                    obj["_source_file"] = Path(path).name
                    obj["_source_line"] = line_num
                    examples.append(obj)
                except json.JSONDecodeError:
                    continue

    return examples


def load_augmented_examples() -> list:
    """Load augmented JSONL files from augmented/ directory.

    These are produced by augment.py (disfluency, ASR noise, JSON shuffle,
    paraphrase, hard negatives, Dolly general data).

    C3 fix: Hard negatives are verified against schema before inclusion.
    """
    augmented_dir = TRAINING_DIR / "augmented"
    if not augmented_dir.exists():
        return []

    files = sorted(glob.glob(str(augmented_dir / "*.jsonl")))
    if not files:
        return []

    examples = []
    for path in files:
        with open(path, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "user_input" not in obj or "expected_output" not in obj:
                        continue
                    obj["_source_file"] = Path(path).name
                    obj["_source_line"] = line_num
                    examples.append(obj)
                except json.JSONDecodeError:
                    continue

    return examples


def verify_hard_negatives(examples: list, config: dict) -> tuple:
    """Verify hard negative examples against Ora's schemas.

    C3 fix: Hard negatives are generated by LLM and may have schema errors.
    This step was previously done ad-hoc during augmentation but not in the
    prepare.py pipeline itself. Now it's a formal verification step.

    Returns: (verified_list, rejected_count)
    """
    try:
        from verify import TrainingDataVerifier
    except ImportError:
        # If verify.py isn't importable, add scripts/ to path
        import sys
        sys.path.insert(0, str(SCRIPT_DIR))
        from verify import TrainingDataVerifier

    verifier = TrainingDataVerifier(config)
    verified = []
    rejected = 0

    hard_negatives = [ex for ex in examples
                      if ex.get("augmentation") == "hard_negative"]
    non_hard_negatives = [ex for ex in examples
                          if ex.get("augmentation") != "hard_negative"]

    for ex in hard_negatives:
        result = verifier.verify_example(ex, 0)
        if result.valid:
            verified.append(ex)
        else:
            rejected += 1

    return non_hard_negatives + verified, rejected


# ── Step 2: Classify examples by category ───────────────────────────────────


def classify_example(example: dict) -> str:
    """Determine the category of an example based on its structure.

    Returns one of: 'tool_calls', 'device_commands', 'conversation',
    'edge_cases', or 'general'.
    Works on both raw examples (with 'category'/'expected_output') and
    ChatML-formatted examples (with '_category' or 'conversations').
    """
    # If _category is already set (by format step), use it
    cat = example.get("_category", "")
    if cat in ("tool_calls", "device_commands", "conversation", "edge_cases",
               "general"):
        return cat

    # If category is set (by generate.py or augment.py), use it
    cat = example.get("category", "")
    if cat in ("tool_calls", "device_commands", "conversation", "edge_cases",
               "general"):
        return cat

    # Try inferring from expected_output (raw format)
    out = example.get("expected_output", {})

    # If not found, try inferring from ChatML assistant message
    if not out and "conversations" in example:
        convs = example["conversations"]
        if len(convs) >= 3:
            try:
                out = json.loads(convs[2].get("value", "{}"))
            except (json.JSONDecodeError, TypeError):
                out = {}

    has_tool = "tool" in out
    has_actions = "actions" in out
    has_say = "say" in out

    if has_say:
        return "conversation"
    elif has_tool:
        return "tool_calls"
    elif has_actions:
        return "device_commands"
    else:
        return "edge_cases"


def get_output_format(example: dict) -> str:
    """Determine the output FORMAT of an example (for system prompt selection).

    Edge cases can be tool-format or device-format — this function detects which.
    General (Dolly) data uses 'general' format with its own simple prompt.
    Returns: 'tool', 'device', 'conversation', or 'general'.
    """
    # General data gets its own prompt
    cat = example.get("category", example.get("_category", ""))
    if cat == "general":
        return "general"

    out = example.get("expected_output", {})
    if "say" in out:
        return "conversation"
    elif "tool" in out:
        return "tool"
    elif "actions" in out:
        return "device"
    else:
        # Fallback — check for status + other keys
        if "speak" in out or "options" in out:
            return "tool"
        elif "question" in out and "missing" in out:
            return "device"
        return "tool"  # default


# ── Step 3: Exact deduplication ─────────────────────────────────────────────


def exact_dedup(examples: list) -> tuple:
    """Remove examples with identical dedup keys (case-insensitive, stripped).

    W2 fix: For hard negatives, the dedup key includes both user_input AND
    expected_output. This prevents dropping intentional hard-negative pairs
    where the same input maps to different outputs (e.g., "set it for 5"
    as timer vs alarm). For all other examples, dedup is on user_input only.

    Returns: (deduplicated_list, removed_count)
    """
    seen = set()
    unique = []
    removed = 0

    for ex in examples:
        input_key = ex["user_input"].strip().lower()
        # W2 fix: include expected_output in dedup key for hard negatives
        if ex.get("augmentation") == "hard_negative":
            output_str = json.dumps(ex["expected_output"], sort_keys=True,
                                    ensure_ascii=False)
            key = f"{input_key}||{output_str}"
        else:
            key = input_key
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(ex)

    return unique, removed


# ── Step 4: Semantic deduplication ──────────────────────────────────────────


def semantic_dedup(examples: list, threshold: float = 0.93) -> tuple:
    """Remove near-duplicate examples using TF-IDF cosine similarity.

    Groups examples by category first (only dedup within same category).
    Within each category, computes TF-IDF vectors and removes examples
    that are too similar to an already-kept example.

    W13 fix: Hard negatives (augmentation="hard_negative") are exempt from
    semantic dedup because they are intentionally similar to existing
    examples with different outputs.

    Args:
        examples: List of example dicts.
        threshold: Cosine similarity threshold above which to remove (0.0-1.0).

    Returns: (deduplicated_list, removed_count)
    """
    if threshold >= 1.0:
        return examples, 0

    # W13 fix: Separate hard negatives — they are exempt from semantic dedup
    hard_negatives = [ex for ex in examples
                      if ex.get("augmentation") == "hard_negative"]
    regular_examples = [ex for ex in examples
                        if ex.get("augmentation") != "hard_negative"]

    # Group regular examples by category
    by_category = defaultdict(list)
    for ex in regular_examples:
        cat = classify_example(ex)
        by_category[cat].append(ex)

    kept = []
    total_removed = 0

    for cat, cat_examples in by_category.items():
        if len(cat_examples) < 2:
            kept.extend(cat_examples)
            continue

        # Build TF-IDF matrix for user_inputs in this category
        texts = [ex["user_input"] for ex in cat_examples]
        vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",  # character n-grams with word boundaries
            ngram_range=(2, 4),  # 2-4 char n-grams
            max_features=5000,
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
        except ValueError:
            # Empty vocabulary — keep all
            kept.extend(cat_examples)
            continue

        # Compute pairwise similarities
        sim_matrix = cosine_similarity(tfidf_matrix)

        # Greedy dedup: keep first, remove later duplicates
        to_remove = set()
        for i in range(len(cat_examples)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(cat_examples)):
                if j in to_remove:
                    continue
                if sim_matrix[i, j] >= threshold:
                    to_remove.add(j)

        removed_count = len(to_remove)
        total_removed += removed_count

        for i, ex in enumerate(cat_examples):
            if i not in to_remove:
                kept.append(ex)

    # W13 fix: Add hard negatives back (they bypass semantic dedup)
    kept.extend(hard_negatives)

    return kept, total_removed


# ── Step 5: Format into ChatML conversations ───────────────────────────────


def format_chatml(example: dict, system_prompts: dict) -> dict:
    """Convert a training example into Unsloth/ChatML conversation format.

    The format is:
    {
        "conversations": [
            {"from": "system", "value": "<system prompt>"},
            {"from": "human", "value": "<user input>"},
            {"from": "gpt", "value": "<expected JSON output>"}
        ]
    }

    This is the ShareGPT format that Unsloth's standardize_sharegpt expects.
    """
    output_format = get_output_format(example)
    system_prompt = system_prompts.get(output_format, "")

    # The assistant response is the JSON output as a compact string
    assistant_response = json.dumps(
        example["expected_output"], ensure_ascii=False, separators=(",", ":")
    )

    return {
        "conversations": [
            {"from": "system", "value": system_prompt},
            {"from": "human", "value": example["user_input"]},
            {"from": "gpt", "value": assistant_response},
        ]
    }


def sharegpt_to_mlx_chat(sharegpt_item: dict) -> dict:
    """Convert a ShareGPT conversation to mlx-lm chat format.

    ShareGPT: {"conversations": [{"from": "system/human/gpt", "value": "..."}]}
    mlx-lm:   {"messages": [{"role": "system/user/assistant", "content": "..."}]}
    """
    role_map = {"system": "system", "human": "user", "gpt": "assistant"}
    messages = []
    for turn in sharegpt_item["conversations"]:
        role = role_map.get(turn["from"], turn["from"])
        messages.append({"role": role, "content": turn["value"]})
    return {"messages": messages}


# ── Step 6: Similarity-aware stratified train/val split ─────────────────────


def cluster_examples(examples: list, threshold: float = 0.75) -> list:
    """Cluster examples by text similarity using SequenceMatcher.

    Returns a list of clusters, where each cluster is a list of example
    indices. Examples within a cluster have >= threshold similarity to at
    least one other member.

    This ensures that semantically similar examples (e.g. "set alarm for 8"
    and "set alarm for 9") are grouped together and never split across
    train/val sets.

    Uses SequenceMatcher (same as our evaluation metric) rather than TF-IDF
    for consistency — if two examples would score as "similar" in eval,
    they must be in the same cluster.
    """
    from difflib import SequenceMatcher

    if not examples:
        return []

    texts = []
    for ex in examples:
        if "conversations" in ex:
            convs = ex.get("conversations", [{}])
            texts.append(convs[1].get("value", "").strip().lower()
                         if len(convs) > 1 else "")
        else:
            texts.append(ex.get("user_input", "").strip().lower())

    n = len(texts)

    # Union-find clustering
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Compare all pairs — O(n^2) but n is small per category (~300 max)
    for i in range(n):
        for j in range(i + 1, n):
            ratio = SequenceMatcher(None, texts[i], texts[j]).ratio()
            if ratio >= threshold:
                union(i, j)

    # Group by cluster root
    clusters_map = defaultdict(list)
    for i in range(n):
        clusters_map[find(i)].append(i)

    return list(clusters_map.values())


def stratified_split(
    examples: list, val_ratio: float = 0.1, seed: int = 42,
    cluster_threshold: float = 0.75,
) -> tuple:
    """Split examples into train/val sets with cluster-aware stratification.

    Instead of randomly assigning individual examples, this:
    1. Groups examples by category
    2. Within each category, clusters semantically similar examples
    3. Assigns entire clusters to train or val (never split a cluster)
    4. Maintains approximate val_ratio per category

    This prevents data leakage where "set alarm for 8" ends up in train
    and "set alarm for 9" ends up in val — inflating eval scores.

    Returns: (train_list, val_list)
    """
    rng = random.Random(seed)

    by_category = defaultdict(list)
    for ex in examples:
        cat = classify_example(ex)
        by_category[cat].append(ex)

    train = []
    val = []
    cluster_stats = {}

    for cat, cat_examples in sorted(by_category.items()):
        # Cluster within this category
        clusters = cluster_examples(cat_examples, threshold=cluster_threshold)

        # Shuffle cluster order for randomness, then sort by size ascending
        # so we fill val with small clusters first (better granularity)
        rng.shuffle(clusters)
        clusters.sort(key=len)

        n_target_val = max(1, int(len(cat_examples) * val_ratio))
        cat_val = []
        cat_train = []
        val_count = 0

        # First pass: assign small clusters to val until we hit target.
        # Only pick clusters that won't overshoot val by more than 50%.
        # If no cluster is small enough, fall back to splitting the
        # smallest available cluster (preserving the guarantee that
        # most similar examples stay together).
        remaining = []
        for cluster in clusters:
            cluster_items = [cat_examples[i] for i in cluster]
            if val_count < n_target_val and \
               val_count + len(cluster_items) <= n_target_val * 1.5:
                cat_val.extend(cluster_items)
                val_count += len(cluster_items)
            else:
                remaining.append((cluster, cluster_items))

        # Second pass: everything else goes to train
        for _, cluster_items in remaining:
            cat_train.extend(cluster_items)

        # Fallback: if val is still empty, randomly pick individual
        # examples from the largest cluster (last resort)
        if not cat_val and cat_train:
            n_pick = min(n_target_val, len(cat_train))
            rng.shuffle(cat_train)
            cat_val = cat_train[:n_pick]
            cat_train = cat_train[n_pick:]

        # If val ended up empty (unlikely), move smallest cluster there
        if not cat_val and clusters:
            smallest = min(clusters, key=len)
            cluster_items = [cat_examples[i] for i in smallest]
            for item in cluster_items:
                if item in cat_train:
                    cat_train.remove(item)
                    cat_val.append(item)

        train.extend(cat_train)
        val.extend(cat_val)

        n_singletons = sum(1 for c in clusters if len(c) == 1)
        cluster_stats[cat] = {
            "examples": len(cat_examples),
            "clusters": len(clusters),
            "singletons": n_singletons,
            "largest_cluster": max(len(c) for c in clusters) if clusters else 0,
            "train": len(cat_train),
            "val": len(cat_val),
        }

    # Shuffle both sets
    rng.shuffle(train)
    rng.shuffle(val)

    # Print cluster stats
    print("\n   Cluster-aware split details:")
    for cat, s in sorted(cluster_stats.items()):
        print(f"     {cat}: {s['examples']} examples -> "
              f"{s['clusters']} clusters "
              f"({s['singletons']} singletons, "
              f"largest={s['largest_cluster']}) -> "
              f"{s['train']} train + {s['val']} val")

    return train, val


# ── Step 7: Save final output ───────────────────────────────────────────────


def save_jsonl(examples: list, path: Path):
    """Save examples as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def save_stats(stats: dict, path: Path):
    """Save dataset statistics as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)


# ── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Prepare verified training data for fine-tuning"
    )
    parser.add_argument(
        "--sim-threshold",
        type=float,
        default=0.93,
        help="Cosine similarity threshold for semantic dedup (default: 0.93)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation set ratio (default: 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--skip-semantic-dedup",
        action="store_true",
        help="Skip semantic (TF-IDF) deduplication, only do exact dedup",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.75,
        help="TF-IDF similarity threshold for clustering examples in train/val "
             "split. Examples above this threshold are kept together in the same "
             "set. Lower = stricter separation. (default: 0.75)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats without saving files",
    )
    parser.add_argument(
        "--full-prompts",
        action="store_true",
        help="Use full Ora production prompts instead of condensed training prompts "
             "(WARNING: most examples will exceed max_seq_length and get truncated)",
    )

    args = parser.parse_args()

    # Load config
    config = load_config()

    print("=" * 60)
    print("Preparing training data")
    print("=" * 60)

    # ── Load system prompts ──────────────────────────────────────────────

    if args.full_prompts:
        print("\n1. Loading FULL system prompts (--full-prompts)...")
        print("   WARNING: Most examples will exceed max_seq_length!")
        tool_prompt = load_system_prompt(config, "tool_system")
        device_prompt = load_system_prompt(config, "agentic_system")
        convo_prompt = load_system_prompt(config, "conversation_system")

        # Inject tools/devices descriptions if the prompts have placeholders
        tools_desc = load_tools_description(config)
        devices_desc = load_devices_description(config)

        if "{tools}" in tool_prompt and tools_desc:
            tool_prompt = tool_prompt.replace("{tools}", tools_desc)
        if "{devices}" in device_prompt and devices_desc:
            device_prompt = device_prompt.replace("{devices}", devices_desc)

        system_prompts = {
            "tool": tool_prompt,
            "device": device_prompt,
            "conversation": convo_prompt,
            "general": (
                "You are a helpful, concise assistant. Answer the user's question "
                "directly and briefly. Respond in JSON format with these keys: "
                '"say" (your answer), "question" (follow-up question or null), '
                '"continue_conversation" (boolean), "cancelled" (boolean, always false).'
            ),
        }
    else:
        print("\n1. Loading CONDENSED training prompts...")
        system_prompts = load_condensed_prompts()

    for fmt, prompt in system_prompts.items():
        print(f"   {fmt}: {len(prompt)} chars")

    # ── Load verified examples ───────────────────────────────────────────

    print("\n2. Loading verified examples...")
    raw_examples = load_verified_examples()
    print(f"   Loaded {len(raw_examples)} examples from verified/")

    # Also load augmented data if available
    augmented = load_augmented_examples()
    if augmented:
        print(f"   Loaded {len(augmented)} augmented examples from augmented/")
        aug_types = Counter(ex.get("augmentation", "unknown") for ex in augmented)
        for aug_type, count in sorted(aug_types.items()):
            print(f"     {aug_type}: {count}")

        # C3 fix: Verify hard negatives against schema before inclusion
        n_hard = sum(1 for ex in augmented
                     if ex.get("augmentation") == "hard_negative")
        if n_hard > 0:
            print(f"\n   Verifying {n_hard} hard negatives against schema...")
            augmented, n_rejected = verify_hard_negatives(augmented, config)
            if n_rejected > 0:
                print(f"   Rejected {n_rejected} hard negatives with schema errors")
            else:
                print(f"   All {n_hard} hard negatives passed verification")

        raw_examples.extend(augmented)
        print(f"   Total: {len(raw_examples)} examples")

    # Category breakdown
    raw_cats = Counter(classify_example(ex) for ex in raw_examples)
    for cat, count in sorted(raw_cats.items()):
        print(f"   {cat}: {count}")

    # ── Exact deduplication ──────────────────────────────────────────────

    print("\n3. Exact deduplication (case-insensitive user_input)...")
    deduped, exact_removed = exact_dedup(raw_examples)
    print(f"   Removed {exact_removed} exact duplicates")
    print(f"   Remaining: {len(deduped)}")

    # ── Semantic deduplication ───────────────────────────────────────────

    semantic_removed = 0
    if not args.skip_semantic_dedup:
        print(
            f"\n4. Semantic deduplication (TF-IDF cosine, threshold={args.sim_threshold})..."
        )
        deduped, semantic_removed = semantic_dedup(deduped, args.sim_threshold)
        print(f"   Removed {semantic_removed} near-duplicates")
        print(f"   Remaining: {len(deduped)}")
    else:
        print("\n4. Semantic deduplication SKIPPED")

    # Post-dedup category breakdown
    dedup_cats = Counter(classify_example(ex) for ex in deduped)
    print("\n   Post-dedup breakdown:")
    for cat, count in sorted(dedup_cats.items()):
        print(f"   {cat}: {count}")

    # ── Format into ChatML ───────────────────────────────────────────────

    print("\n5. Formatting into ChatML conversations...")
    formatted = []
    for ex in deduped:
        chatml = format_chatml(ex, system_prompts)
        # Preserve category for stratified split
        chatml["_category"] = classify_example(ex)
        formatted.append(chatml)

    # Verify assistant responses are valid JSON
    json_errors = 0
    for item in formatted:
        assistant_text = item["conversations"][2]["value"]
        try:
            json.loads(assistant_text)
        except json.JSONDecodeError:
            json_errors += 1

    print(f"   Formatted {len(formatted)} conversations")
    if json_errors:
        print(f"   WARNING: {json_errors} responses are not valid JSON!")
    else:
        print("   All assistant responses are valid JSON")

    # ── Stratified split ─────────────────────────────────────────────────

    print(
        f"\n6. Cluster-aware stratified split "
        f"(val_ratio={args.val_ratio}, cluster_threshold={args.cluster_threshold}, "
        f"seed={args.seed})..."
    )
    train_set, val_set = stratified_split(
        formatted, val_ratio=args.val_ratio, seed=args.seed,
        cluster_threshold=args.cluster_threshold,
    )

    train_cats = Counter(ex["_category"] for ex in train_set)
    val_cats = Counter(ex["_category"] for ex in val_set)

    print(f"   Train: {len(train_set)} examples")
    for cat, count in sorted(train_cats.items()):
        print(f"     {cat}: {count}")
    print(f"   Val: {len(val_set)} examples")
    for cat, count in sorted(val_cats.items()):
        print(f"     {cat}: {count}")

    # ── Remove internal metadata before saving ───────────────────────────

    for item in train_set + val_set:
        item.pop("_category", None)

    # ── Token length analysis ────────────────────────────────────────────

    print("\n7. Response length analysis (chars)...")
    response_lengths = []
    for item in train_set + val_set:
        resp = item["conversations"][2]["value"]
        response_lengths.append(len(resp))

    response_lengths.sort()
    print(f"   Min: {min(response_lengths)}")
    print(f"   Median: {response_lengths[len(response_lengths) // 2]}")
    print(f"   Mean: {sum(response_lengths) / len(response_lengths):.0f}")
    print(f"   Max: {max(response_lengths)}")
    print(f"   P95: {response_lengths[int(len(response_lengths) * 0.95)]}")
    print(f"   P99: {response_lengths[int(len(response_lengths) * 0.99)]}")

    # ── Compile stats ────────────────────────────────────────────────────

    stats = {
        "raw_examples": len(raw_examples),
        "raw_categories": dict(sorted(raw_cats.items())),
        "exact_duplicates_removed": exact_removed,
        "semantic_duplicates_removed": semantic_removed,
        "semantic_threshold": args.sim_threshold,
        "post_dedup_total": len(deduped),
        "post_dedup_categories": dict(sorted(dedup_cats.items())),
        "train_total": len(train_set),
        "train_categories": dict(sorted(train_cats.items())),
        "val_total": len(val_set),
        "val_categories": dict(sorted(val_cats.items())),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "response_length_stats": {
            "min": min(response_lengths),
            "median": response_lengths[len(response_lengths) // 2],
            "mean": round(sum(response_lengths) / len(response_lengths), 1),
            "max": max(response_lengths),
            "p95": response_lengths[int(len(response_lengths) * 0.95)],
            "p99": response_lengths[int(len(response_lengths) * 0.99)],
        },
    }

    # ── Save or dry-run ──────────────────────────────────────────────────

    if args.dry_run:
        print("\n" + "=" * 60)
        print("DRY RUN — no files saved")
        print("=" * 60)
        print(json.dumps(stats, indent=2))
        return

    final_dir = TRAINING_DIR / "final"
    print(f"\n8. Saving to {final_dir}/...")

    save_jsonl(train_set, final_dir / "train.jsonl")
    print(f"   train.jsonl: {len(train_set)} examples")

    save_jsonl(val_set, final_dir / "val.jsonl")
    print(f"   val.jsonl: {len(val_set)} examples")

    save_stats(stats, final_dir / "stats.json")
    print(f"   stats.json: saved")

    # ── Save mlx-lm chat format ──────────────────────────────────────────

    mlx_dir = final_dir / "mlx"
    print(f"\n9. Saving mlx-lm chat format to {mlx_dir}/...")

    mlx_train = [sharegpt_to_mlx_chat(item) for item in train_set]
    mlx_val = [sharegpt_to_mlx_chat(item) for item in val_set]

    save_jsonl(mlx_train, mlx_dir / "train.jsonl")
    print(f"   train.jsonl: {len(mlx_train)} examples")

    # NOTE: mlx-lm expects "valid.jsonl" (not "val.jsonl") for validation data.
    # The ShareGPT output above uses "val.jsonl" for historical reasons.
    save_jsonl(mlx_val, mlx_dir / "valid.jsonl")
    print(f"   valid.jsonl: {len(mlx_val)} examples")

    print("\n" + "=" * 60)
    print(f"Done! {len(train_set)} train + {len(val_set)} val = "
          f"{len(train_set) + len(val_set)} total")
    print(f"Removed: {exact_removed} exact + {semantic_removed} semantic "
          f"= {exact_removed + semantic_removed} duplicates")
    print("=" * 60)


if __name__ == "__main__":
    main()

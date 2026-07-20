"""
Download Databricks Dolly 15k and convert to ChatML format for Ora voice assistant.
Filters for short responses (<200 tokens ideal, hard cap 500 tokens).
Samples ~600 diverse examples across all categories.

License: CC BY-SA 3.0 (commercial use OK)
Source: https://huggingface.co/datasets/databricks/databricks-dolly-15k
"""

import json
import random
from datasets import load_dataset
from transformers import AutoTokenizer

# ── Config ───────────────────────────────────────────────────────────────
SEED = 42
TARGET_TOTAL = 600  # aim for 600, gives buffer within 500-700 range
MAX_RESPONSE_TOKENS = 200  # ideal max for voice assistant
HARD_MAX_TOKENS = 500  # absolute ceiling
MIN_RESPONSE_TOKENS = 5  # skip trivially short responses
OUTPUT_FILE = "dolly_chatml_600.jsonl"
TOKENIZER_NAME = "meta-llama/Llama-3.2-3B"  # or whatever 3B model you're targeting

SYSTEM_PROMPT = (
    "You are Ora, a helpful and concise voice assistant. "
    "Give short, clear, accurate answers. "
    "Be friendly but brief — the user is listening, not reading."
)

# ── Load ─────────────────────────────────────────────────────────────────
print("Loading Dolly 15k...")
ds = load_dataset("databricks/databricks-dolly-15k", split="train")
print(f"Loaded {len(ds)} examples")

# Try to load tokenizer for accurate token counting; fall back to word estimate
try:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))
    print(f"Using tokenizer: {TOKENIZER_NAME}")
except Exception:
    def count_tokens(text: str) -> int:
        return int(len(text.split()) * 1.3)  # rough word→token estimate
    print("Using word-count estimate for token counting")

# ── Filter for short responses ───────────────────────────────────────────
print("\nFiltering for response length...")
filtered = []
for row in ds:
    response = row["response"].strip()
    instruction = row["instruction"].strip()
    
    if not response or not instruction:
        continue
    
    n_tokens = count_tokens(response)
    
    if MIN_RESPONSE_TOKENS <= n_tokens <= MAX_RESPONSE_TOKENS:
        filtered.append({
            "instruction": instruction,
            "context": row.get("context", "").strip(),
            "response": response,
            "category": row["category"],
            "response_tokens": n_tokens,
        })

print(f"After filtering (<={MAX_RESPONSE_TOKENS} tokens): {len(filtered)} examples")

# ── Show category distribution ───────────────────────────────────────────
from collections import Counter
cats = Counter(r["category"] for r in filtered)
print("\nCategory distribution (filtered):")
for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
    print(f"  {cat}: {count}")

# ── Stratified sample across categories ──────────────────────────────────
random.seed(SEED)

# Calculate per-category target (proportional, with minimum 20 per category)
n_cats = len(cats)
per_cat_min = 20
per_cat_base = max(per_cat_min, TARGET_TOTAL // n_cats)

sampled = []
remaining_budget = TARGET_TOTAL

# Group by category
by_cat = {}
for row in filtered:
    by_cat.setdefault(row["category"], []).append(row)

# Sample from each category
for cat in sorted(by_cat.keys()):
    pool = by_cat[cat]
    random.shuffle(pool)
    n_take = min(len(pool), per_cat_base, remaining_budget)
    sampled.extend(pool[:n_take])
    remaining_budget -= n_take

# If we still have budget, fill from remaining pool
if remaining_budget > 0:
    already = set(id(r) for r in sampled)
    leftover = [r for r in filtered if id(r) not in already]
    random.shuffle(leftover)
    sampled.extend(leftover[:remaining_budget])

print(f"\nSampled {len(sampled)} examples")

# ── Show final category distribution ─────────────────────────────────────
final_cats = Counter(r["category"] for r in sampled)
print("\nFinal category distribution:")
for cat, count in sorted(final_cats.items(), key=lambda x: -x[1]):
    print(f"  {cat}: {count}")

# ── Convert to ChatML format ────────────────────────────────────────────
def to_chatml(row: dict) -> dict:
    """Convert a Dolly row to ChatML messages format."""
    # Build user message: instruction + optional context
    user_content = row["instruction"]
    if row["context"]:
        user_content += f"\n\nContext:\n{row['context']}"
    
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": row["response"]},
        ]
    }

chatml_data = [to_chatml(row) for row in sampled]

# ── Write output ─────────────────────────────────────────────────────────
with open(OUTPUT_FILE, "w") as f:
    for item in chatml_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"\nWrote {len(chatml_data)} examples to {OUTPUT_FILE}")

# ── Stats ────────────────────────────────────────────────────────────────
response_lens = [r["response_tokens"] for r in sampled]
print(f"\nResponse token stats:")
print(f"  Min:    {min(response_lens)}")
print(f"  Max:    {max(response_lens)}")
print(f"  Mean:   {sum(response_lens) / len(response_lens):.0f}")
print(f"  Median: {sorted(response_lens)[len(response_lens)//2]}")

# ── Preview ──────────────────────────────────────────────────────────────
print("\n── Sample output ──")
print(json.dumps(chatml_data[0], indent=2, ensure_ascii=False))

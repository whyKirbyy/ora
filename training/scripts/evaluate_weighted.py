#!/usr/bin/env python3
from __future__ import annotations

"""Weighted field-level evaluation for Ora voice assistant.

Replaces exact-match scoring with a weighted per-field scoring system that
gives partial credit for semantically correct but not character-exact outputs.

Usage:
    python scripts/evaluate_weighted.py \
        --input eval/inference_outputs_v4.jsonl \
        --output eval/weighted_results_v4.json

    # Optional: include Claude-judge results for correlation analysis
    python scripts/evaluate_weighted.py \
        --input eval/inference_outputs_v4.jsonl \
        --judge eval/results/eval_details.jsonl \
        --output eval/weighted_results_v4.json
"""

import argparse
import json
import math
import re
import string
import sys
from collections import defaultdict
from pathlib import Path

# ── Weight definitions ──────────────────────────────────────────────────────

TOOL_WEIGHTS = {
    "status": 0.20,       # exact match
    "tool": 0.30,         # exact match (critical)
    "params": 0.30,       # per-param comparison
    "missing": 0.05,      # exact match or both null
    "question": 0.05,     # semantic similarity if both non-null, exact if one is null
    "speak": 0.05,        # semantic similarity
    "options": 0.05,      # set equality
}

DEVICE_WEIGHTS = {
    "status": 0.20,
    "actions": 0.50,      # per-action comparison (device + property + value)
    "missing": 0.05,
    "question": 0.05,
    "scene": 0.20,        # exact match
}

CONVERSATION_WEIGHTS = {
    "say": 0.40,                 # semantic similarity (NOT exact match!)
    "question": 0.20,            # semantic similarity or both null
    "continue_conversation": 0.25,  # exact match (boolean)
    "cancelled": 0.15,           # exact match (boolean)
}


# ── Text similarity (heuristic, no ML) ──────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into word tokens."""
    if not text:
        return []
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.split()


def _extract_entities(text: str) -> set[str]:
    """Extract numbers and capitalized words as key entities."""
    entities = set()
    if not text:
        return entities
    # Numbers (integers & decimals)
    for m in re.finditer(r'\b\d+(?:\.\d+)?\b', text):
        entities.add(m.group())
    # Capitalized words (proper nouns) — from original text before lowering
    for m in re.finditer(r'\b[A-Z][a-z]+\b', text):
        entities.add(m.group().lower())
    return entities


# Common stop words to ignore when computing content overlap
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "out", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "each", "every", "both", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "because", "but", "and", "or", "if", "while",
    "about", "up", "its", "it", "this", "that", "these", "those", "i",
    "me", "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "they", "them", "their", "what", "which", "who", "whom",
})


def _content_words(tokens: list[str]) -> set[str]:
    """Filter to content words (remove stop words)."""
    return {t for t in tokens if t not in _STOP_WORDS and len(t) > 1}


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Generate bigrams from token list."""
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def semantic_similarity(expected: str, actual: str) -> float:
    """Heuristic semantic similarity score between two text strings.

    Uses content-word recall (not Jaccard) as the primary signal, since
    for voice assistant evaluation a concise correct answer that captures
    the key information should score highly even with different phrasing.

    Scoring components:
      1. Content-word recall from expected (0.45 weight)
      2. Bigram overlap F1 (0.15 weight) — rewards phrase-level match
      3. Entity recall: numbers & proper nouns (0.30 weight)
      4. Full-token Jaccard overlap (0.10 weight) — overall similarity

    Returns a float in [0, 1].
    """
    if expected is None and actual is None:
        return 1.0
    if expected is None or actual is None:
        return 0.0
    if not isinstance(expected, str) or not isinstance(actual, str):
        return 1.0 if expected == actual else 0.0

    # Trivial exact match
    if expected.strip().lower() == actual.strip().lower():
        return 1.0

    exp_tokens = _tokenize(expected)
    act_tokens = _tokenize(actual)

    if not exp_tokens and not act_tokens:
        return 1.0
    if not exp_tokens or not act_tokens:
        return 0.0

    # ── 1. Content-word recall (most important) ──
    exp_content = _content_words(exp_tokens)
    act_content = _content_words(act_tokens)

    if exp_content:
        content_recall = len(exp_content & act_content) / len(exp_content)
    else:
        # All stop words — fall back to full token overlap
        content_recall = (len(set(exp_tokens) & set(act_tokens))
                          / len(set(exp_tokens)))

    # ── 2. Bigram overlap F1 ──
    exp_bigrams = _bigrams(exp_tokens)
    act_bigrams = _bigrams(act_tokens)

    if exp_bigrams and act_bigrams:
        bigram_inter = len(exp_bigrams & act_bigrams)
        bigram_prec = bigram_inter / len(act_bigrams) if act_bigrams else 0
        bigram_rec = bigram_inter / len(exp_bigrams) if exp_bigrams else 0
        bigram_f1 = (2 * bigram_prec * bigram_rec /
                     (bigram_prec + bigram_rec)
                     if (bigram_prec + bigram_rec) > 0 else 0)
    else:
        bigram_f1 = 0.0

    # ── 3. Entity recall (numbers and proper nouns) ──
    exp_entities = _extract_entities(expected)
    act_entities = _extract_entities(actual)

    if exp_entities:
        entity_recall = len(exp_entities & act_entities) / len(exp_entities)
    else:
        # No entities to match — give full credit
        entity_recall = 1.0

    # ── 4. Full Jaccard (tie-breaker) ──
    exp_set = set(exp_tokens)
    act_set = set(act_tokens)
    union = exp_set | act_set
    jaccard = len(exp_set & act_set) / len(union) if union else 0.0

    # ── Combine ──
    score = (content_recall * 0.45
             + bigram_f1 * 0.15
             + entity_recall * 0.30
             + jaccard * 0.10)

    return min(max(score, 0.0), 1.0)


# ── Comparison functions ────────────────────────────────────────────────────

def exact_match(expected, actual) -> float:
    """Return 1.0 if values are equal, 0.0 otherwise."""
    if expected is None and actual is None:
        return 1.0
    if expected == actual:
        return 1.0
    # Case-insensitive string comparison
    if isinstance(expected, str) and isinstance(actual, str):
        if expected.strip().lower() == actual.strip().lower():
            return 1.0
    return 0.0


def null_match(expected, actual) -> float:
    """Match where both null/None is perfect, one null is 0."""
    if expected is None and actual is None:
        return 1.0
    if expected is None or actual is None:
        return 0.0
    # Both non-null — delegate to semantic similarity for strings
    if isinstance(expected, str) and isinstance(actual, str):
        return semantic_similarity(expected, actual)
    return 1.0 if expected == actual else 0.0


def numeric_tolerance(expected, actual, rel_tol: float = 0.05,
                      abs_tol: float = 2.0) -> float:
    """Compare numeric values with tolerance: ±5% or ±2 absolute."""
    if expected is None and actual is None:
        return 1.0
    try:
        exp_num = float(expected)
        act_num = float(actual)
    except (TypeError, ValueError):
        # Fall back to exact string match
        return exact_match(expected, actual)

    if exp_num == act_num:
        return 1.0
    if math.isclose(exp_num, act_num, rel_tol=rel_tol, abs_tol=abs_tol):
        return 1.0
    # Partial credit: how close are they?
    if exp_num == 0:
        return 0.0
    ratio = abs(act_num - exp_num) / max(abs(exp_num), 1e-9)
    if ratio < 0.1:
        return 0.8
    if ratio < 0.2:
        return 0.5
    return 0.0


def set_similarity(expected: list | None, actual: list | None) -> float:
    """Jaccard set similarity for options arrays."""
    if expected is None and actual is None:
        return 1.0
    if expected is None or actual is None:
        return 0.0
    if not isinstance(expected, list) or not isinstance(actual, list):
        return 1.0 if expected == actual else 0.0
    if not expected and not actual:
        return 1.0

    exp_set = set(str(x).lower() for x in expected)
    act_set = set(str(x).lower() for x in actual)

    if not exp_set and not act_set:
        return 1.0

    intersection = exp_set & act_set
    union = exp_set | act_set
    return len(intersection) / len(union) if union else 0.0


# ── Numeric value fields (for smart tolerance) ─────────────────────────────

NUMERIC_PROPERTIES = {
    "volume", "temperature", "brightness", "speed", "level",
    "percent", "percentage", "duration", "angle", "degrees",
    "temp", "dim", "fan_speed",
}


def _is_numeric_param(key: str, value) -> bool:
    """Check if a parameter should use numeric tolerance."""
    if key.lower() in NUMERIC_PROPERTIES:
        return True
    try:
        float(value)
        return key.lower() in NUMERIC_PROPERTIES
    except (TypeError, ValueError):
        return False


# ── Per-param comparison for tool_calls ─────────────────────────────────────

def compare_params(expected: dict | None, actual: dict | None) -> float:
    """Compare tool parameters, giving per-param scores."""
    if expected is None and actual is None:
        return 1.0
    if expected is None or actual is None:
        # One is None, other exists
        if not expected and not actual:
            return 1.0
        return 0.0
    if not isinstance(expected, dict):
        expected = {}
    if not isinstance(actual, dict):
        actual = {}

    if not expected and not actual:
        return 1.0

    all_keys = set(expected.keys()) | set(actual.keys())
    if not all_keys:
        return 1.0

    total_score = 0.0
    for key in all_keys:
        exp_val = expected.get(key)
        act_val = actual.get(key)

        if exp_val is None and act_val is None:
            total_score += 1.0
        elif exp_val is None or act_val is None:
            total_score += 0.0
        elif _is_numeric_param(key, exp_val):
            total_score += numeric_tolerance(exp_val, act_val)
        elif isinstance(exp_val, str) and isinstance(act_val, str):
            # For expression-like params, check functional equivalence
            if exp_val.strip().lower() == act_val.strip().lower():
                total_score += 1.0
            elif _normalize_expression(exp_val) == _normalize_expression(act_val):
                total_score += 1.0
            else:
                # Partial credit via similarity
                total_score += semantic_similarity(exp_val, act_val)
        elif isinstance(exp_val, list) and isinstance(act_val, list):
            total_score += set_similarity(exp_val, act_val)
        else:
            total_score += exact_match(exp_val, act_val)

    return total_score / len(all_keys)


def _normalize_expression(expr: str) -> str:
    """Normalize math expressions for comparison."""
    # Remove spaces around operators
    expr = re.sub(r'\s+', '', expr.lower())
    return expr


# ── Action list comparison for device_commands ──────────────────────────────

def compare_actions(expected: list | None, actual: list | None) -> float:
    """Compare device action lists.

    Match actions by device name, then compare property and value per matched
    action. Unmatched actions score 0.
    """
    if expected is None and actual is None:
        return 1.0
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        if not expected and not actual:
            return 1.0
        return 0.0

    if not isinstance(expected, list):
        expected = []
    if not isinstance(actual, list):
        actual = []

    if not expected and not actual:
        return 1.0
    if not expected:
        # Actual has extra actions — penalize slightly
        return 0.0

    total_score = 0.0
    used_indices = set()

    for exp_action in expected:
        best_score = 0.0
        best_idx = -1

        exp_device = str(exp_action.get("device", "")).lower().strip()

        for j, act_action in enumerate(actual):
            if j in used_indices:
                continue

            act_device = str(act_action.get("device", "")).lower().strip()

            # Device must match (or be equivalent)
            device_match = _devices_equivalent(exp_device, act_device)
            if not device_match:
                continue

            # Property comparison
            exp_prop = str(exp_action.get("property", "")).lower().strip()
            act_prop = str(act_action.get("property", "")).lower().strip()
            prop_score = 1.0 if exp_prop == act_prop else 0.0

            # Value comparison
            exp_val = exp_action.get("value")
            act_val = act_action.get("value")
            val_score = _compare_action_value(exp_val, act_val)

            # Action score: device (matched) + property weight + value weight
            action_score = (1.0 * 0.3) + (prop_score * 0.3) + (val_score * 0.4)

            if action_score > best_score:
                best_score = action_score
                best_idx = j

        if best_idx >= 0:
            used_indices.add(best_idx)

        total_score += best_score

    # Penalize extra actions in actual that weren't matched
    extra_actions = len(actual) - len(used_indices)
    total_possible = len(expected)

    # Extra actions reduce score proportionally
    if extra_actions > 0:
        penalty = extra_actions / (total_possible + extra_actions)
        total_score *= (1.0 - penalty * 0.5)  # 50% penalty weight for extras

    return total_score / total_possible if total_possible > 0 else 1.0


def _devices_equivalent(a: str, b: str) -> bool:
    """Check if two device names refer to the same device."""
    if a == b:
        return True
    # Normalize underscores/spaces
    a_norm = a.replace("_", " ").replace("-", " ").strip()
    b_norm = b.replace("_", " ").replace("-", " ").strip()
    return a_norm == b_norm


def _compare_action_value(expected, actual) -> float:
    """Compare action values with type-appropriate logic."""
    if expected is None and actual is None:
        return 1.0
    if expected is None or actual is None:
        return 0.0

    # Try numeric tolerance first
    try:
        exp_num = float(expected)
        act_num = float(actual)
        return numeric_tolerance(exp_num, act_num)
    except (TypeError, ValueError):
        pass

    # String comparison
    if isinstance(expected, str) and isinstance(actual, str):
        if expected.strip().lower() == actual.strip().lower():
            return 1.0
        return 0.0

    # Boolean
    if isinstance(expected, bool) and isinstance(actual, bool):
        return 1.0 if expected == actual else 0.0

    return 1.0 if expected == actual else 0.0


# ── Category scoring functions ──────────────────────────────────────────────

def score_tool_calls(expected: dict, actual: dict) -> tuple[float, dict]:
    """Score a tool_calls example. Returns (weighted_score, field_scores)."""
    if actual is None:
        return 0.0, {k: 0.0 for k in TOOL_WEIGHTS}

    field_scores = {}

    field_scores["status"] = exact_match(
        expected.get("status"), actual.get("status"))
    field_scores["tool"] = exact_match(
        expected.get("tool"), actual.get("tool"))
    field_scores["params"] = compare_params(
        expected.get("params"), actual.get("params"))
    field_scores["missing"] = null_match(
        expected.get("missing"), actual.get("missing"))
    field_scores["question"] = null_match(
        expected.get("question"), actual.get("question"))
    field_scores["speak"] = null_match(
        expected.get("speak"), actual.get("speak"))
    field_scores["options"] = set_similarity(
        expected.get("options"), actual.get("options"))

    # If tool is wrong, cap total score at 0.3 (nothing else matters much)
    tool_wrong = field_scores["tool"] < 1.0

    weighted = sum(
        field_scores[k] * TOOL_WEIGHTS[k] for k in TOOL_WEIGHTS
    )

    if tool_wrong:
        weighted = min(weighted, 0.30)

    return weighted, field_scores


def score_device_commands(expected: dict, actual: dict) -> tuple[float, dict]:
    """Score a device_commands example."""
    if actual is None:
        return 0.0, {k: 0.0 for k in DEVICE_WEIGHTS}

    field_scores = {}

    field_scores["status"] = exact_match(
        expected.get("status"), actual.get("status"))
    field_scores["actions"] = compare_actions(
        expected.get("actions"), actual.get("actions"))
    field_scores["missing"] = null_match(
        expected.get("missing"), actual.get("missing"))
    field_scores["question"] = null_match(
        expected.get("question"), actual.get("question"))
    field_scores["scene"] = exact_match(
        expected.get("scene"), actual.get("scene"))

    weighted = sum(
        field_scores[k] * DEVICE_WEIGHTS[k] for k in DEVICE_WEIGHTS
    )

    return weighted, field_scores


def score_conversation(expected: dict, actual: dict) -> tuple[float, dict]:
    """Score a conversation example."""
    if actual is None:
        return 0.0, {k: 0.0 for k in CONVERSATION_WEIGHTS}

    field_scores = {}

    field_scores["say"] = semantic_similarity(
        expected.get("say"), actual.get("say"))
    field_scores["question"] = null_match(
        expected.get("question"), actual.get("question"))
    field_scores["continue_conversation"] = exact_match(
        expected.get("continue_conversation"),
        actual.get("continue_conversation"))
    field_scores["cancelled"] = exact_match(
        expected.get("cancelled"), actual.get("cancelled"))

    weighted = sum(
        field_scores[k] * CONVERSATION_WEIGHTS[k]
        for k in CONVERSATION_WEIGHTS
    )

    return weighted, field_scores


def score_example(expected: dict, actual: dict,
                  category: str) -> tuple[float, dict]:
    """Route to the right scoring function."""
    if category == "tool_calls":
        return score_tool_calls(expected, actual)
    elif category == "device_commands":
        return score_device_commands(expected, actual)
    elif category == "conversation":
        return score_conversation(expected, actual)
    else:
        # Fallback: try to detect from fields
        if "tool" in (expected or {}):
            return score_tool_calls(expected, actual)
        elif "actions" in (expected or {}):
            return score_device_commands(expected, actual)
        elif "say" in (expected or {}):
            return score_conversation(expected, actual)
        return 0.0, {}


# ── Main evaluation pipeline ───────────────────────────────────────────────

def load_inference_outputs(path: Path) -> list[dict]:
    """Load inference output JSONL."""
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def load_judge_results(path: Path) -> dict[int, dict]:
    """Load Claude-as-judge results, indexed by example index."""
    judge_map = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                result = json.loads(line)
                judge_map[result["index"]] = result
    return judge_map


def run_weighted_evaluation(examples: list[dict],
                            judge_results: dict[int, dict] | None = None
                            ) -> dict:
    """Run weighted evaluation on all examples."""
    per_example = []
    by_category = defaultdict(lambda: {
        "count": 0, "scores": [], "perfect_score_count": 0,
        "field_totals": defaultdict(list),
    })
    score_distribution = defaultdict(int)

    # Tracking for comparison metrics
    exact_match_count = 0
    weighted_ge_08_count = 0
    judge_comparison = []

    for ex in examples:
        idx = ex["index"]
        category = ex["category"]
        expected = ex.get("expected")
        actual = ex.get("actual")
        is_exact = ex.get("exact_match", False)

        if is_exact:
            exact_match_count += 1

        # Score
        if expected is None or actual is None:
            weighted_score = 0.0
            field_scores = {}
        else:
            weighted_score, field_scores = score_example(
                expected, actual, category)

        # Track
        cat_data = by_category[category]
        cat_data["count"] += 1
        cat_data["scores"].append(weighted_score)
        if weighted_score >= 0.999:
            cat_data["perfect_score_count"] += 1
        for field, score in field_scores.items():
            cat_data["field_totals"][field].append(score)

        if weighted_score >= 0.8:
            weighted_ge_08_count += 1

        # Score distribution bucket
        bucket_idx = min(int(weighted_score * 10), 9)
        bucket_label = f"{bucket_idx * 0.1:.1f}-{(bucket_idx + 1) * 0.1:.1f}"
        score_distribution[bucket_label] += 1

        # Judge comparison
        if judge_results and idx in judge_results:
            jr = judge_results[idx]
            judge_comparison.append({
                "index": idx,
                "category": category,
                "weighted_score": weighted_score,
                "judge_pass": jr["judge"]["pass"],
                "judge_score": jr["judge"]["score"],
                "exact_match": is_exact,
            })

        per_example.append({
            "index": idx,
            "category": category,
            "exact_match": is_exact,
            "weighted_score": round(weighted_score, 4),
            "field_scores": {k: round(v, 4) for k, v in field_scores.items()},
        })

    # Aggregate
    all_scores = [e["weighted_score"] for e in per_example]
    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0

    category_summary = {}
    for cat, data in by_category.items():
        scores = data["scores"]
        cat_avg = sum(scores) / len(scores) if scores else 0.0
        field_avgs = {}
        for field, vals in data["field_totals"].items():
            field_avgs[field] = round(sum(vals) / len(vals), 4) if vals else 0.0

        category_summary[cat] = {
            "count": data["count"],
            "avg_score": round(cat_avg, 4),
            "perfect_score_count": data["perfect_score_count"],
            "field_averages": field_avgs,
        }

    # Sort distribution
    sorted_dist = {}
    for i in range(10):
        label = f"{i * 0.1:.1f}-{(i + 1) * 0.1:.1f}"
        sorted_dist[label] = score_distribution.get(label, 0)

    # Build comparison section
    comparison = {
        "total": len(examples),
        "exact_match_count": exact_match_count,
        "exact_match_rate": round(exact_match_count / len(examples), 4)
            if examples else 0,
        "weighted_ge_0.8_count": weighted_ge_08_count,
        "weighted_ge_0.8_rate": round(weighted_ge_08_count / len(examples), 4)
            if examples else 0,
        "gain_from_weighted": weighted_ge_08_count - exact_match_count,
    }

    # Judge correlation
    judge_correlation = None
    if judge_comparison:
        judge_correlation = _compute_judge_correlation(judge_comparison)

    result = {
        "total": len(examples),
        "avg_weighted_score": round(avg_score, 4),
        "by_category": category_summary,
        "score_distribution": sorted_dist,
        "comparison_with_exact_match": comparison,
        "per_example": per_example,
    }

    if judge_correlation:
        result["judge_correlation"] = judge_correlation

    return result


def _compute_judge_correlation(comparisons: list[dict]) -> dict:
    """Compute correlation between weighted score and Claude judge."""
    n = len(comparisons)
    if n == 0:
        return {}

    # Agreement matrix: weighted >= 0.8 vs judge pass
    w_pass_j_pass = 0
    w_pass_j_fail = 0
    w_fail_j_pass = 0
    w_fail_j_fail = 0

    weighted_scores = []
    judge_scores = []

    # Per-category tracking
    by_cat = defaultdict(lambda: {
        "weighted_scores": [], "judge_scores": [],
        "wpp": 0, "wpf": 0, "wfp": 0, "wff": 0,
    })

    for c in comparisons:
        ws = c["weighted_score"]
        jp = c["judge_pass"]
        js = c["judge_score"]
        cat = c.get("category", "unknown")

        weighted_scores.append(ws)
        judge_scores.append(js / 10.0)  # Normalize to 0-1

        by_cat[cat]["weighted_scores"].append(ws)
        by_cat[cat]["judge_scores"].append(js / 10.0)

        w_ge_08 = ws >= 0.8
        if w_ge_08 and jp:
            w_pass_j_pass += 1
            by_cat[cat]["wpp"] += 1
        elif w_ge_08 and not jp:
            w_pass_j_fail += 1
            by_cat[cat]["wpf"] += 1
        elif not w_ge_08 and jp:
            w_fail_j_pass += 1
            by_cat[cat]["wfp"] += 1
        else:
            w_fail_j_fail += 1
            by_cat[cat]["wff"] += 1

    # Pearson correlation
    pearson = _pearson_r(weighted_scores, judge_scores)

    # Spearman rank correlation
    spearman = _spearman_rho(weighted_scores, judge_scores)

    # Agreement rate
    agreement = (w_pass_j_pass + w_fail_j_fail) / n

    # Per-category agreement
    cat_agreement = {}
    for cat, data in by_cat.items():
        cat_n = len(data["weighted_scores"])
        if cat_n > 0:
            cat_agree = (data["wpp"] + data["wff"]) / cat_n
            cat_agreement[cat] = {
                "n": cat_n,
                "agreement_rate": round(cat_agree, 4),
                "pearson_r": round(
                    _pearson_r(data["weighted_scores"],
                               data["judge_scores"]) or 0, 4),
            }

    return {
        "n": n,
        "agreement_matrix": {
            "weighted_pass_judge_pass": w_pass_j_pass,
            "weighted_pass_judge_fail": w_pass_j_fail,
            "weighted_fail_judge_pass": w_fail_j_pass,
            "weighted_fail_judge_fail": w_fail_j_fail,
        },
        "agreement_rate": round(agreement, 4),
        "pearson_r": round(pearson, 4) if pearson is not None else None,
        "spearman_rho": round(spearman, 4) if spearman is not None else None,
        "by_category": cat_agreement,
        "avg_weighted_score": round(
            sum(weighted_scores) / n, 4),
        "avg_judge_score_normalized": round(
            sum(judge_scores) / n, 4),
    }


def _pearson_r(x: list[float], y: list[float]) -> float | None:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n < 3:
        return None

    mean_x = sum(x) / n
    mean_y = sum(y) / n

    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    var_x = sum((xi - mean_x) ** 2 for xi in x)
    var_y = sum((yi - mean_y) ** 2 for yi in y)

    denom = math.sqrt(var_x * var_y)
    if denom < 1e-12:
        return None
    return cov / denom


def _rank(values: list[float]) -> list[float]:
    """Assign ranks to values, handling ties with average rank."""
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman_rho(x: list[float], y: list[float]) -> float | None:
    """Compute Spearman rank correlation coefficient."""
    if len(x) < 3:
        return None
    return _pearson_r(_rank(x), _rank(y))


# ── CLI ─────────────────────────────────────────────────────────────────────

def print_report(results: dict):
    """Print human-readable report to stdout."""
    print("=" * 72)
    print("  WEIGHTED FIELD-LEVEL EVALUATION RESULTS")
    print("=" * 72)

    print(f"\n  Total examples:      {results['total']}")
    print(f"  Avg weighted score:  {results['avg_weighted_score']:.4f}")

    # By category
    print(f"\n  {'Category':<20} {'Count':>5} {'Avg Score':>10} "
          f"{'Perfect':>8} {'Perfect %':>10}")
    print(f"  {'-'*20} {'-'*5} {'-'*10} {'-'*8} {'-'*10}")

    for cat in sorted(results["by_category"]):
        data = results["by_category"][cat]
        pct = data["perfect_score_count"] / data["count"] * 100 \
            if data["count"] else 0
        print(f"  {cat:<20} {data['count']:>5} {data['avg_score']:>10.4f} "
              f"{data['perfect_score_count']:>8} {pct:>9.1f}%")

    # Field averages per category
    print(f"\n  Field-level averages:")
    for cat in sorted(results["by_category"]):
        data = results["by_category"][cat]
        if not data.get("field_averages"):
            continue
        print(f"\n    {cat}:")
        for field, avg in sorted(data["field_averages"].items()):
            bar = "#" * int(avg * 30)
            print(f"      {field:<28} {avg:.4f}  {bar}")

    # Score distribution
    print(f"\n  Score distribution:")
    for bucket, count in results["score_distribution"].items():
        bar = "#" * count
        print(f"    {bucket}:  {count:>4}  {bar}")

    # Comparison with exact match
    comp = results["comparison_with_exact_match"]
    print(f"\n  Comparison: Weighted (>=0.8) vs Exact Match")
    print(f"  {'-'*50}")
    print(f"    Exact match count:     {comp['exact_match_count']:>5} "
          f"({comp['exact_match_rate']*100:.1f}%)")
    print(f"    Weighted >= 0.8 count: {comp['weighted_ge_0.8_count']:>5} "
          f"({comp['weighted_ge_0.8_rate']*100:.1f}%)")
    print(f"    Gain from weighted:    {comp['gain_from_weighted']:>+5} examples")

    # Judge correlation
    if results.get("judge_correlation"):
        jc = results["judge_correlation"]
        print(f"\n  Correlation with Claude Judge (n={jc['n']}):")
        print(f"  {'-'*50}")
        am = jc["agreement_matrix"]
        print(f"    Weighted pass + Judge pass:  {am['weighted_pass_judge_pass']:>4}")
        print(f"    Weighted pass + Judge fail:  {am['weighted_pass_judge_fail']:>4}")
        print(f"    Weighted fail + Judge pass:  {am['weighted_fail_judge_pass']:>4}")
        print(f"    Weighted fail + Judge fail:  {am['weighted_fail_judge_fail']:>4}")
        print(f"    Agreement rate:              {jc['agreement_rate']:.4f}")
        if jc.get("pearson_r") is not None:
            print(f"    Pearson r:                   {jc['pearson_r']:.4f}")
        if jc.get("spearman_rho") is not None:
            print(f"    Spearman rho:                {jc['spearman_rho']:.4f}")
        print(f"    Avg weighted score:          {jc['avg_weighted_score']:.4f}")
        print(f"    Avg judge score (norm.):     {jc['avg_judge_score_normalized']:.4f}")

        # Per-category agreement
        if jc.get("by_category"):
            print(f"\n    Per-category agreement:")
            for cat in sorted(jc["by_category"]):
                cd = jc["by_category"][cat]
                print(f"      {cat:<20} agreement={cd['agreement_rate']:.3f}  "
                      f"pearson={cd['pearson_r']:.3f}  (n={cd['n']})")

    print("\n" + "=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Weighted field-level evaluation for Ora"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to inference_outputs JSONL file"
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to save results JSON"
    )
    parser.add_argument(
        "--judge", default=None,
        help="Path to Claude-as-judge eval_details.jsonl (optional)"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Load data
    examples = load_inference_outputs(input_path)
    print(f"Loaded {len(examples)} examples from {input_path}")

    judge_results = None
    if args.judge:
        judge_path = Path(args.judge)
        if judge_path.exists():
            judge_results = load_judge_results(judge_path)
            print(f"Loaded {len(judge_results)} judge results from {judge_path}")
        else:
            print(f"WARNING: Judge file not found: {judge_path}")

    # Run evaluation
    results = run_weighted_evaluation(examples, judge_results)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")

    # Print report
    print_report(results)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Data augmentation pipeline for Ora training data.

Augments existing verified training examples to improve diversity and
prevent overfitting. Three augmentation strategies:

1. DISFLUENCY: Rule-based injection of speech disfluencies, filler words,
   politeness frames, wake-word prefixes, and false starts. Simulates real
   voice assistant input.

2. ASR_NOISE: Rule-based simulation of Automatic Speech Recognition errors:
   number/word swaps, phonetic confusions, spacing errors, word dropout.

3. JSON_SHUFFLE: Shuffles key ordering in JSON outputs to create semantically
   equivalent but token-different training variants.

4. PARAPHRASE: Uses GLM-4.7 API to generate diverse rephrasings of user
   inputs while keeping JSON outputs identical.

5. HARD_NEGATIVES: Uses GLM-4.7 API to generate near-boundary examples
   where similar inputs require different outputs.

Usage:
    python scripts/augment.py disfluency --ratio 0.3
    python scripts/augment.py asr_noise --ratio 0.25
    python scripts/augment.py json_shuffle --variants 2
    python scripts/augment.py paraphrase --variants 3 --count 5
    python scripts/augment.py hard_negatives --count 5
    python scripts/augment.py all --output augmented/

Environment:
    ZHIPU_API_KEY: Required for paraphrase and hard_negatives modes.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml required. Install with: pip install pyyaml")
    sys.exit(1)


# ── Paths ───────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
CONFIG_PATH = TRAINING_DIR / "config.yaml"


def load_config():
    """Load config.yaml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# ── Data Loading ────────────────────────────────────────────────────────────


def load_verified_examples() -> list:
    """Load all verified JSONL batches."""
    verified_dir = TRAINING_DIR / "verified"
    if not verified_dir.exists():
        print("ERROR: No verified/ directory found")
        sys.exit(1)

    examples = []
    for path in sorted(verified_dir.glob("batch_*.jsonl")):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "user_input" in obj and "expected_output" in obj:
                        examples.append(obj)
                except json.JSONDecodeError:
                    continue
    return examples


def classify_example(example: dict) -> str:
    """Determine category from example structure."""
    cat = example.get("category", "")
    if cat in ("tool_calls", "device_commands", "conversation", "edge_cases"):
        return cat
    out = example.get("expected_output", {})
    if "say" in out:
        return "conversation"
    elif "tool" in out:
        return "tool_calls"
    elif "actions" in out:
        return "device_commands"
    return "edge_cases"


def save_augmented(examples: list, output_dir: Path, prefix: str) -> Path:
    """Save augmented examples as a JSONL batch file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find next available batch number
    existing = list(output_dir.glob(f"{prefix}_*.jsonl"))
    if existing:
        nums = []
        for p in existing:
            try:
                nums.append(int(p.stem.split("_")[-1]))
            except ValueError:
                continue
        next_num = max(nums) + 1 if nums else 1
    else:
        next_num = 1

    path = output_dir / f"{prefix}_{next_num:03d}.jsonl"
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return path


# ════════════════════════════════════════════════════════════════════════════
# 1. DISFLUENCY INJECTION
# ════════════════════════════════════════════════════════════════════════════


# Filler words that can appear at the start or mid-sentence
FILLERS_START = [
    "um", "uh", "so", "like", "well", "okay so", "hmm", "hey",
    "oh", "ah", "right", "alright", "ok", "so like",
]

FILLERS_MID = [
    "um", "uh", "like", "you know", "basically", "sort of", "kind of",
    "I think", "I guess", "actually", "er",
]

# Politeness frames
POLITE_PREFIXES = [
    "hey Ora", "Ora", "hey Ora,", "yo Ora", "ok Ora",
    "please", "can you please", "could you", "would you mind",
    "can you", "I need you to", "I'd like you to", "do me a favor and",
    "go ahead and", "if you could",
]

POLITE_SUFFIXES = [
    "please", "thanks", "if you can", "for me",
    "would you", "real quick", "when you get a chance",
]

# W12 fix: False start filler vocabulary changed from command verbs
# ("set the", "turn", "make the", "put") to non-command fillers that
# won't confuse the model with real action words.
FALSE_START_FILLERS = ["wait", "so", "I mean", "sorry", "hold on"]

# False start patterns — the first word(s) get repeated or replaced
# W6 fix: patterns now accept (words, rng) to use seeded RNG instead of
# unseeded random.choice.
FALSE_START_PATTERNS = [
    # Repeat first word: "turn— turn on the lights"
    lambda words, rng: f"{words[0]}— {' '.join(words)}" if len(words) > 1 else ' '.join(words),
    # Start with non-command filler then correct: "wait— turn on the lights"
    lambda words, rng: f"{rng.choice(FALSE_START_FILLERS)}— {' '.join(words)}" if len(words) > 1 else ' '.join(words),
    # Trailing correction: "lights on no wait off"
    None,  # handled separately
]


def inject_disfluency(text: str, rng: random.Random,
                      filler_prob: float = 0.3,
                      mid_filler_prob: float = 0.2,
                      polite_prob: float = 0.25,
                      false_start_prob: float = 0.12,
                      suffix_prob: float = 0.15) -> str:
    """Inject speech disfluencies into a user input string.

    Each modification is applied independently with its own probability,
    so an input can get multiple modifications (or none).

    Args:
        text: Original user input.
        rng: Random instance for reproducibility.
        filler_prob: Probability of prepending a filler word.
        mid_filler_prob: Probability of inserting a mid-sentence filler.
        polite_prob: Probability of adding a politeness frame.
        false_start_prob: Probability of adding a false start.
        suffix_prob: Probability of adding a polite suffix.

    Returns:
        Modified text (or original if no modifications applied).
    """
    result = text.strip()
    modified = False

    # False start (apply first, before other modifications)
    if rng.random() < false_start_prob and len(result.split()) > 2:
        words = result.split()
        pattern = rng.choice([p for p in FALSE_START_PATTERNS if p is not None])
        result = pattern(words, rng)
        modified = True

    # Prepend filler word
    if rng.random() < filler_prob:
        filler = rng.choice(FILLERS_START)
        # Don't stack fillers at the start
        if not result.lower().startswith(tuple(FILLERS_START)):
            sep = ", " if rng.random() < 0.5 else " "
            result = filler + sep + result[0].lower() + result[1:]
            modified = True

    # Politeness prefix
    if rng.random() < polite_prob:
        prefix = rng.choice(POLITE_PREFIXES)
        # Don't stack with existing prefixes
        if not result.lower().startswith(tuple(POLITE_PREFIXES)):
            sep = ", " if rng.random() < 0.5 else " "
            result = prefix + sep + result[0].lower() + result[1:]
            modified = True

    # Mid-sentence filler
    if rng.random() < mid_filler_prob and len(result.split()) > 3:
        words = result.split()
        # Insert filler at a random position (not first or last)
        pos = rng.randint(1, len(words) - 2)
        filler = rng.choice(FILLERS_MID)
        words.insert(pos, filler)
        result = " ".join(words)
        modified = True

    # Polite suffix
    if rng.random() < suffix_prob:
        suffix = rng.choice(POLITE_SUFFIXES)
        if not result.rstrip(".!?").lower().endswith(tuple(POLITE_SUFFIXES)):
            result = result.rstrip(".!?") + " " + suffix
            modified = True

    return result if modified else text


def augment_disfluency(examples: list, ratio: float = 0.3,
                       seed: int = 42) -> list:
    """Apply disfluency injection to a fraction of examples.

    Args:
        examples: List of training example dicts.
        ratio: Fraction of examples to augment (0.0-1.0).
        seed: Random seed.

    Returns:
        List of NEW augmented examples (originals not included).
    """
    rng = random.Random(seed)
    augmented = []

    # Select which examples to augment
    candidates = list(range(len(examples)))
    rng.shuffle(candidates)
    n_augment = max(1, int(len(examples) * ratio))
    selected = candidates[:n_augment]

    for idx in selected:
        ex = deepcopy(examples[idx])
        original_input = ex["user_input"]
        new_input = inject_disfluency(original_input, rng)

        # Only keep if actually modified
        if new_input != original_input:
            ex["user_input"] = new_input
            ex["augmentation"] = "disfluency"
            ex["original_input"] = original_input
            augmented.append(ex)

    return augmented


# ════════════════════════════════════════════════════════════════════════════
# 2. ASR NOISE SIMULATION
# ════════════════════════════════════════════════════════════════════════════


# Number to word mappings
NUMBER_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred",
}
WORD_NUMBERS = {v: k for k, v in NUMBER_WORDS.items()}

# Common phonetic confusion pairs (ASR errors)
# C2 fix: Removed destructive pairs that destroy semantic intent:
#   ("on", "own"), ("off", "of"), ("set", "said"), ("close", "clothes"),
#   ("heat", "heed") — these change the user's command meaning but keep
#   the original expected output, teaching the model wrong mappings.
PHONETIC_CONFUSIONS = [
    ("light", "lite"), ("lights", "lites"),
    ("turn", "tern"), ("right", "write"), ("to", "too"),
    ("for", "four"), ("two", "to"), ("too", "to"),
    ("their", "there"),
    ("fan", "van"), ("time", "thyme"), ("timer", "timmer"),
    ("alarm", "alerm"), ("lock", "lok"),
    ("cool", "kool"), ("what", "wut"),
    ("degrees", "degress"), ("volume", "volum"),
    ("brightness", "brightnes"), ("kitchen", "kichen"),
    ("bedroom", "bedoom"), ("living", "livin"),
    ("temperature", "temperture"), ("thermostat", "thermstat"),
    ("calculator", "calclator"), ("converter", "convertor"),
    ("minutes", "minuts"), ("seconds", "secnds"), ("hours", "ours"),
]


def apply_asr_noise(text: str, rng: random.Random,
                    number_swap_prob: float = 0.3,
                    phonetic_prob: float = 0.2,
                    spacing_prob: float = 0.1,
                    word_dropout_prob: float = 0.08) -> str:
    """Simulate common ASR transcription errors.

    Args:
        text: Original user input.
        rng: Random instance.
        number_swap_prob: Probability of converting digits to words or vice versa.
        phonetic_prob: Probability of applying a phonetic confusion.
        spacing_prob: Probability of a spacing error (merge/split words).
        word_dropout_prob: Probability of dropping a word.

    Returns:
        Modified text with simulated ASR errors.
    """
    result = text
    modified = False

    # Number ↔ word swap
    if rng.random() < number_swap_prob:
        # Try digit → word
        for digit, word in NUMBER_WORDS.items():
            # Only swap standalone numbers (word boundaries)
            pattern = r'\b' + re.escape(digit) + r'\b'
            if re.search(pattern, result):
                if rng.random() < 0.5:
                    result = re.sub(pattern, word, result, count=1)
                    modified = True
                    break

        # Try word → digit (if no digit→word swap happened)
        if not modified:
            for word, digit in WORD_NUMBERS.items():
                pattern = r'\b' + re.escape(word) + r'\b'
                if re.search(pattern, result, re.IGNORECASE):
                    if rng.random() < 0.5:
                        result = re.sub(pattern, digit, result, count=1,
                                        flags=re.IGNORECASE)
                        modified = True
                        break

    # Phonetic confusion
    # W5 fix: shuffle a local copy, not the global PHONETIC_CONFUSIONS list
    if rng.random() < phonetic_prob:
        confusions = list(PHONETIC_CONFUSIONS)
        rng.shuffle(confusions)
        for original, confused in confusions:
            pattern = r'\b' + re.escape(original) + r'\b'
            if re.search(pattern, result, re.IGNORECASE):
                result = re.sub(pattern, confused, result, count=1,
                                flags=re.IGNORECASE)
                modified = True
                break

    # Spacing error (merge two words or split one)
    if rng.random() < spacing_prob:
        words = result.split()
        if len(words) > 2:
            # Merge two adjacent words
            pos = rng.randint(0, len(words) - 2)
            words[pos] = words[pos] + words[pos + 1]
            words.pop(pos + 1)
            result = " ".join(words)
            modified = True

    # Word dropout (drop a non-critical word)
    if rng.random() < word_dropout_prob:
        words = result.split()
        if len(words) > 3:
            # Don't drop the first or last word
            drop_idx = rng.randint(1, len(words) - 2)
            words.pop(drop_idx)
            result = " ".join(words)
            modified = True

    return result if modified else text


def augment_asr_noise(examples: list, ratio: float = 0.25,
                      seed: int = 43) -> list:
    """Apply ASR noise simulation to a fraction of examples.

    Args:
        examples: List of training example dicts.
        ratio: Fraction of examples to augment.
        seed: Random seed.

    Returns:
        List of NEW augmented examples.
    """
    rng = random.Random(seed)
    augmented = []

    candidates = list(range(len(examples)))
    rng.shuffle(candidates)
    n_augment = max(1, int(len(examples) * ratio))
    selected = candidates[:n_augment]

    for idx in selected:
        ex = deepcopy(examples[idx])
        original_input = ex["user_input"]
        new_input = apply_asr_noise(original_input, rng)

        if new_input != original_input:
            ex["user_input"] = new_input
            ex["augmentation"] = "asr_noise"
            ex["original_input"] = original_input
            augmented.append(ex)

    return augmented


# ════════════════════════════════════════════════════════════════════════════
# 3. JSON OUTPUT KEY SHUFFLING
# ════════════════════════════════════════════════════════════════════════════


def shuffle_json_keys(obj, rng: random.Random):
    """Recursively shuffle the keys of a JSON-serializable object.

    Args:
        obj: A dict, list, or primitive value.
        rng: Random instance.

    Returns:
        A new object with shuffled key order at every dict level.
    """
    if isinstance(obj, dict):
        keys = list(obj.keys())
        rng.shuffle(keys)
        return {k: shuffle_json_keys(obj[k], rng) for k in keys}
    elif isinstance(obj, list):
        return [shuffle_json_keys(item, rng) for item in obj]
    else:
        return obj


def augment_json_shuffle(examples: list, variants: int = 2,
                         seed: int = 44) -> list:
    """Create variants with shuffled JSON key ordering.

    Each variant has the same semantic meaning but different token sequence,
    teaching the model that key order doesn't matter.

    Args:
        examples: List of training example dicts.
        variants: Number of shuffled variants per example.
        seed: Random seed.

    Returns:
        List of NEW augmented examples.
    """
    rng = random.Random(seed)
    augmented = []

    for ex in examples:
        original_output = ex["expected_output"]
        original_json = json.dumps(original_output, ensure_ascii=False,
                                   separators=(",", ":"))

        for v in range(variants):
            shuffled = shuffle_json_keys(original_output, rng)
            shuffled_json = json.dumps(shuffled, ensure_ascii=False,
                                       separators=(",", ":"))

            # Only keep if the JSON string actually changed
            if shuffled_json != original_json:
                new_ex = deepcopy(ex)
                new_ex["expected_output"] = shuffled
                new_ex["augmentation"] = "json_shuffle"
                new_ex["original_input"] = ex["user_input"]
                augmented.append(new_ex)

    return augmented


# ════════════════════════════════════════════════════════════════════════════
# 4. LLM-BASED PARAPHRASING (via GLM-4.7)
# ════════════════════════════════════════════════════════════════════════════


def build_paraphrase_prompt(examples_batch: list, variants: int = 3) -> dict:
    """Build a prompt for GLM-4.7 to paraphrase user inputs.

    The prompt instructs GLM to rephrase user inputs while keeping the
    exact same JSON output. Returns multiple variants per input.

    Args:
        examples_batch: List of examples to paraphrase (max ~15 per call).
        variants: Number of paraphrases to generate per input.

    Returns:
        Dict with 'system' and 'user' prompt strings.
    """
    system = (
        "You are a paraphrasing engine for a voice assistant training dataset. "
        "Your job is to rephrase user inputs in diverse ways while keeping "
        "the EXACT SAME meaning and intent.\n\n"
        "RULES:\n"
        "1. Output JSONL — one JSON object per line\n"
        f"2. For each input, generate EXACTLY {variants} paraphrases\n"
        '3. Each line: {{"original": "<original text>", '
        '"paraphrases": ["<variant1>", "<variant2>", ...]}}\n'
        "4. Vary: word order, vocabulary, formality, brevity/verbosity, "
        "sentence structure, contractions\n"
        "5. Preserve: the core intent, any specific values (numbers, names, "
        "devices, times)\n"
        "6. Include at least one VERY terse/telegraphic variant (1-4 words)\n"
        "7. Include at least one casual/colloquial variant with slang\n"
        "8. Do NOT change numbers, device names, or action targets\n"
        "9. Output ONLY the JSONL lines, nothing else"
    )

    lines = []
    for ex in examples_batch:
        lines.append(f'Input: "{ex["user_input"]}"')

    user = (
        f"Paraphrase each of these user inputs into {variants} diverse variants.\n\n"
        + "\n".join(lines) + "\n\n"
        "Remember: output one JSONL line per input, with 'original' and "
        "'paraphrases' keys. Vary style dramatically between variants."
    )

    return {"system": system, "user": user}


def call_glm_api(config: dict, system_prompt: str, user_prompt: str) -> str:
    """Call GLM-4.7 API and return response text."""
    try:
        import requests
    except ImportError:
        print("ERROR: requests package required for API calls")
        sys.exit(1)

    api_key = os.environ.get("ZHIPU_API_KEY")
    if not api_key:
        print("ERROR: ZHIPU_API_KEY environment variable not set")
        sys.exit(1)

    url = f"{config['api']['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config["api"]["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.9,  # Higher for paraphrasing diversity
        "max_tokens": config["generation"]["max_tokens"],
        "thinking": {"type": "disabled"},
    }

    print(f"  Calling {config['api']['model']}...")
    start = time.time()
    try:
        import requests
        response = requests.post(url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
    except Exception as e:
        print(f"  API error: {e}")
        return ""

    elapsed = time.time() - start
    data = response.json()
    content = data["choices"][0]["message"]["content"]

    usage = data.get("usage", {})
    print(f"  Response in {elapsed:.1f}s "
          f"({usage.get('prompt_tokens', '?')} prompt + "
          f"{usage.get('completion_tokens', '?')} completion tokens)")

    return content


def parse_paraphrase_response(response: str) -> dict:
    """Parse GLM's paraphrase response into {original: [paraphrases]}.

    Returns a dict mapping original text to list of paraphrase strings.
    """
    result = {}
    text = response.strip()

    # Strip markdown code blocks
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            original = obj.get("original", "")
            paraphrases = obj.get("paraphrases", [])
            if original and paraphrases:
                result[original] = paraphrases
        except json.JSONDecodeError:
            continue

    return result


def augment_paraphrase(examples: list, config: dict, variants: int = 3,
                       batch_size: int = 15, count: int = 1,
                       seed: int = 45) -> list:
    """Generate paraphrased variants using GLM-4.7 API.

    Args:
        examples: List of training example dicts.
        config: Loaded config dict.
        variants: Paraphrases per example.
        batch_size: Examples per API call.
        count: Number of API calls (batches).
        seed: Random seed for example selection.

    Returns:
        List of NEW augmented examples.
    """
    rng = random.Random(seed)
    augmented = []
    delay = config["api"]["delay_between_requests"]

    # Shuffle and batch
    indices = list(range(len(examples)))
    rng.shuffle(indices)

    total_calls = 0
    for batch_start in range(0, min(len(indices), count * batch_size), batch_size):
        if total_calls >= count:
            break

        batch_indices = indices[batch_start:batch_start + batch_size]
        batch_examples = [examples[i] for i in batch_indices]

        prompts = build_paraphrase_prompt(batch_examples, variants)
        response = call_glm_api(config, prompts["system"], prompts["user"])

        if not response:
            total_calls += 1
            if total_calls < count:
                print(f"  Waiting {delay}s...")
                time.sleep(delay)
            continue

        parsed = parse_paraphrase_response(response)

        # Match paraphrases back to examples
        for ex in batch_examples:
            original = ex["user_input"]
            paraphrases = parsed.get(original, [])
            for para in paraphrases:
                para = para.strip()
                if para and para.lower() != original.lower():
                    new_ex = deepcopy(ex)
                    new_ex["user_input"] = para
                    new_ex["augmentation"] = "paraphrase"
                    new_ex["original_input"] = original
                    augmented.append(new_ex)

        total_calls += 1
        if total_calls < count:
            print(f"  Waiting {delay}s before next batch...")
            time.sleep(delay)

    return augmented


# ════════════════════════════════════════════════════════════════════════════
# 5. HARD NEGATIVES GENERATION (via GLM-4.7)
# ════════════════════════════════════════════════════════════════════════════


def build_hard_negatives_prompt(examples: list, config: dict) -> dict:
    """Build a prompt for GLM-4.7 to generate hard negative examples.

    Hard negatives are input pairs that look similar but require different
    outputs, teaching the model decision boundaries.
    """
    # Show a sample of existing examples for context
    tool_examples = [e for e in examples if classify_example(e) == "tool_calls"][:5]
    device_examples = [e for e in examples if classify_example(e) == "device_commands"][:5]
    convo_examples = [e for e in examples if classify_example(e) == "conversation"][:5]

    sample_block = ""
    for label, group in [("TOOL", tool_examples), ("DEVICE", device_examples),
                         ("CONVERSATION", convo_examples)]:
        for ex in group:
            sample_block += (
                f'{label}: "{ex["user_input"]}" -> '
                f'{json.dumps(ex["expected_output"], ensure_ascii=False)}\n'
            )

    valid_tools = ", ".join(config["validation"]["valid_tools"])
    valid_devices = ", ".join(config["validation"]["valid_devices"])

    system = (
        "You are a training data generator specializing in HARD NEGATIVE examples "
        "for a voice assistant. Hard negatives are pairs of inputs that look very "
        "similar but require DIFFERENT outputs.\n\n"
        "OUTPUT FORMAT: JSONL. Each line has 'user_input' and 'expected_output'.\n\n"
        "HARD NEGATIVE CATEGORIES:\n"
        "1. Tool vs Tool: similar words, different tools\n"
        "   'set it for 5 minutes' (timer) vs 'set it for 5 o'clock' (alarm)\n"
        "2. Device vs Device: similar words, different devices\n"
        "   'turn down the bedroom' (lights? fan? AC?) vs 'turn down the volume' (speakers)\n"
        "3. Tool vs Conversation: looks like a tool request but isn't\n"
        "   'what's 5+3' (calculator) vs 'what's up' (conversation)\n"
        "4. Device vs Conversation: looks like device control but isn't\n"
        "   'turn on the lights' (device) vs 'turn on the charm' (conversation)\n"
        "5. Boundary status: same tool, different status\n"
        "   'set alarm for 8' (needs_confirmation) vs 'set alarm for 8 AM' (complete)\n\n"
        f"VALID TOOLS: {valid_tools}\n"
        f"VALID DEVICES: {valid_devices}\n\n"
        "TOOL FORMAT: {status, tool, params, missing, question, speak, options}\n"
        "DEVICE FORMAT: {status, actions: [{device, property, value}], missing, question}\n"
        "CONVERSATION FORMAT: {say, question, continue_conversation, cancelled}\n\n"
        "CRITICAL RULES:\n"
        "- Each line MUST be a valid JSON with 'user_input' and 'expected_output'\n"
        "- Generate in PAIRS — two consecutive lines that contrast each other\n"
        "- Both lines in a pair must be independently correct\n"
        "- When status is 'error', 'speak' must have a helpful message\n"
        "- When status is 'needs_confirmation', 'options' must be an array\n"
        "- cancel_scheduled requires 'target_type'\n"
        "- Alarm times in 24h format\n"
        "- Output ONLY JSONL lines, no explanations"
    )

    user = (
        f"Here are some existing examples for context:\n{sample_block}\n\n"
        "Generate 20 hard negative examples (10 contrasting pairs). "
        "Each pair should have inputs that LOOK similar but map to DIFFERENT "
        "output types or parameters.\n\n"
        "Include:\n"
        "- 2 pairs: timer vs alarm confusion\n"
        "- 2 pairs: tool request vs conversation\n"
        "- 2 pairs: different devices from ambiguous input\n"
        "- 2 pairs: complete vs needs_info for same intent\n"
        "- 2 pairs: device control vs conversation (figurative language)\n\n"
        "Make the contrasts SUBTLE — the inputs should share multiple words."
    )

    return {"system": system, "user": user}


def augment_hard_negatives(examples: list, config: dict,
                           count: int = 5, seed: int = 46) -> list:
    """Generate hard negative examples using GLM-4.7 API.

    Args:
        examples: Existing examples for context.
        config: Config dict.
        count: Number of API calls.
        seed: Random seed.

    Returns:
        List of NEW hard negative examples.
    """
    delay = config["api"]["delay_between_requests"]
    augmented = []

    for i in range(count):
        print(f"\n--- Hard negatives batch {i+1}/{count} ---")
        prompts = build_hard_negatives_prompt(examples, config)
        response = call_glm_api(config, prompts["system"], prompts["user"])

        if not response:
            if i < count - 1:
                time.sleep(delay)
            continue

        # Parse response
        text = response.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)

        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "user_input" in obj and "expected_output" in obj:
                    obj["augmentation"] = "hard_negative"
                    obj["category"] = classify_example(obj)
                    obj["generated"] = True
                    augmented.append(obj)
            except json.JSONDecodeError:
                continue

        print(f"  Parsed {len(augmented)} hard negatives so far")

        if i < count - 1:
            print(f"  Waiting {delay}s...")
            time.sleep(delay)

    return augmented


# ════════════════════════════════════════════════════════════════════════════
# 6. DOLLY GENERAL DATA DOWNLOAD
# ════════════════════════════════════════════════════════════════════════════


def download_dolly(target_count: int = 600, max_response_words: int = 100,
                   seed: int = 47, output_dir: Path = None) -> list:
    """Download and filter Dolly 15k for general instruction data.

    Filters to short responses, stratified-samples across categories,
    and converts to our training format with a generic system prompt.

    Args:
        target_count: Number of examples to select.
        max_response_words: Maximum words in assistant response.
        seed: Random seed.
        output_dir: Where to save the output JSONL.

    Returns:
        List of examples in our standard format.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package required. Install with: pip install datasets")
        sys.exit(1)

    print("  Downloading databricks/databricks-dolly-15k...")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    print(f"  Loaded {len(ds)} examples")

    # Filter to short responses
    filtered = []
    for item in ds:
        response = item["response"].strip()
        word_count = len(response.split())
        if word_count <= max_response_words and word_count >= 5:
            filtered.append(item)

    print(f"  After length filter (<={max_response_words} words): {len(filtered)}")

    # Group by category for stratified sampling
    by_category = defaultdict(list)
    for item in filtered:
        by_category[item["category"]].append(item)

    print(f"  Categories: {dict((k, len(v)) for k, v in by_category.items())}")

    # Stratified sample
    rng = random.Random(seed)
    selected = []

    if not by_category:
        print("  WARNING: No examples passed the length filter")
        return []

    per_category = max(20, target_count // len(by_category))

    for cat, items in by_category.items():
        rng.shuffle(items)
        n_pick = min(per_category, len(items))
        selected.extend(items[:n_pick])

    # If we have too many, trim randomly
    if len(selected) > target_count:
        rng.shuffle(selected)
        selected = selected[:target_count]

    # If we have too few, add more from any category
    if len(selected) < target_count:
        remaining = [item for item in filtered if item not in selected]
        rng.shuffle(remaining)
        selected.extend(remaining[:target_count - len(selected)])

    print(f"  Selected {len(selected)} examples")

    # Convert to our format
    # For general data, we use a simple system prompt indicating this is
    # a helpful assistant. The model learns general instruction-following
    # as a regularizer alongside the Ora-specific tasks.
    #
    # W3 fix: Parse responses for questions and set continue_conversation
    # based on Dolly category. Open-ended categories (open_qa, brainstorming,
    # creative_writing, general_qa) get continue_conversation=True when the
    # response ends with a question or invites further discussion.
    OPEN_ENDED_CATEGORIES = {
        "open_qa", "brainstorming", "creative_writing", "general_qa",
    }

    examples = []
    for item in selected:
        instruction = item["instruction"].strip()
        context = item.get("context", "").strip()
        response = item["response"].strip()

        # Combine instruction and context
        if context:
            user_input = f"{instruction}\n\nContext: {context}"
        else:
            user_input = instruction

        # W3 fix: Detect questions in response
        # Split on ". " (period-space) to avoid breaking on URLs,
        # abbreviations (U.S.A.), and decimals (3.5).
        question = None
        if response.rstrip().endswith("?"):
            # Extract the last sentence ending with "?"
            # Split on ". " for robustness, then find question sentences
            sentences = response.rstrip().split(". ")
            q_candidates = [s.strip() for s in sentences if "?" in s]
            if q_candidates:
                question = q_candidates[-1].strip()

        # W3 fix: Set continue_conversation based on category and content
        dolly_cat = item.get("category", "")
        continue_conversation = (
            dolly_cat in OPEN_ENDED_CATEGORIES
            or question is not None
        )

        example = {
            "user_input": user_input,
            "expected_output": {
                "say": response,
                "question": question,
                "continue_conversation": continue_conversation,
                "cancelled": False,
            },
            "category": "general",
            "augmentation": "dolly_general",
            "generated": False,
        }
        examples.append(example)

    # Save if output_dir specified
    if output_dir:
        path = save_augmented(examples, output_dir, "dolly")
        print(f"  Saved to {path}")

    return examples


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Data augmentation for Ora training data"
    )
    subparsers = parser.add_subparsers(dest="mode", help="Augmentation mode")

    # Disfluency
    p_dis = subparsers.add_parser("disfluency",
                                   help="Inject speech disfluencies")
    p_dis.add_argument("--ratio", type=float, default=0.3,
                       help="Fraction of examples to augment (default: 0.3)")
    p_dis.add_argument("--seed", type=int, default=42)

    # ASR noise
    p_asr = subparsers.add_parser("asr_noise",
                                   help="Simulate ASR transcription errors")
    p_asr.add_argument("--ratio", type=float, default=0.25,
                       help="Fraction of examples to augment (default: 0.25)")
    p_asr.add_argument("--seed", type=int, default=43)

    # JSON shuffle
    p_json = subparsers.add_parser("json_shuffle",
                                    help="Shuffle JSON output key ordering")
    p_json.add_argument("--variants", type=int, default=2,
                        help="Shuffled variants per example (default: 2)")
    p_json.add_argument("--seed", type=int, default=44)

    # Paraphrase
    p_para = subparsers.add_parser("paraphrase",
                                    help="LLM-based paraphrasing (requires API)")
    p_para.add_argument("--variants", type=int, default=3,
                        help="Paraphrases per input (default: 3)")
    p_para.add_argument("--batch-size", type=int, default=15,
                        help="Examples per API call (default: 15)")
    p_para.add_argument("--count", type=int, default=1,
                        help="Number of API calls (default: 1)")
    p_para.add_argument("--seed", type=int, default=45)

    # Hard negatives
    p_hard = subparsers.add_parser("hard_negatives",
                                    help="Generate hard negatives (requires API)")
    p_hard.add_argument("--count", type=int, default=5,
                        help="Number of API calls (default: 5)")
    p_hard.add_argument("--seed", type=int, default=46)

    # Dolly general data
    p_dolly = subparsers.add_parser("dolly",
                                     help="Download Dolly 15k general data")
    p_dolly.add_argument("--target-count", type=int, default=600,
                         help="Number of examples to select (default: 600)")
    p_dolly.add_argument("--max-words", type=int, default=100,
                         help="Max response words (default: 100)")
    p_dolly.add_argument("--seed", type=int, default=47)

    # All
    p_all = subparsers.add_parser("all", help="Run all augmentation modes")
    p_all.add_argument("--skip-api", action="store_true",
                       help="Skip API-dependent modes (paraphrase, hard_negatives)")
    p_all.add_argument("--skip-dolly", action="store_true",
                       help="Skip Dolly download")
    p_all.add_argument("--seed", type=int, default=42)

    # Common args
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: training/augmented/)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats without saving")

    args = parser.parse_args()

    if not args.mode:
        parser.print_help()
        sys.exit(1)

    output_dir = Path(args.output) if args.output else TRAINING_DIR / "augmented"
    config = load_config()

    # Load base examples
    print("Loading verified examples...")
    examples = load_verified_examples()
    print(f"Loaded {len(examples)} examples\n")

    if args.mode == "disfluency":
        print(f"=== Disfluency injection (ratio={args.ratio}) ===")
        augmented = augment_disfluency(examples, ratio=args.ratio, seed=args.seed)
        print(f"Generated {len(augmented)} disfluent variants")

    elif args.mode == "asr_noise":
        print(f"=== ASR noise simulation (ratio={args.ratio}) ===")
        augmented = augment_asr_noise(examples, ratio=args.ratio, seed=args.seed)
        print(f"Generated {len(augmented)} ASR-noisy variants")

    elif args.mode == "json_shuffle":
        print(f"=== JSON key shuffling (variants={args.variants}) ===")
        augmented = augment_json_shuffle(examples, variants=args.variants,
                                          seed=args.seed)
        print(f"Generated {len(augmented)} key-shuffled variants")

    elif args.mode == "paraphrase":
        print(f"=== LLM paraphrasing (variants={args.variants}, "
              f"batches={args.count}) ===")
        augmented = augment_paraphrase(
            examples, config, variants=args.variants,
            batch_size=args.batch_size, count=args.count, seed=args.seed,
        )
        print(f"Generated {len(augmented)} paraphrased variants")

    elif args.mode == "hard_negatives":
        print(f"=== Hard negatives generation (batches={args.count}) ===")
        augmented = augment_hard_negatives(examples, config, count=args.count,
                                           seed=args.seed)
        print(f"Generated {len(augmented)} hard negatives")

    elif args.mode == "dolly":
        print(f"=== Dolly 15k general data (target={args.target_count}) ===")
        augmented = download_dolly(
            target_count=args.target_count, max_response_words=args.max_words,
            seed=args.seed, output_dir=None,
        )
        print(f"Selected {len(augmented)} Dolly examples")

    elif args.mode == "all":
        print("=== Running ALL augmentation modes ===\n")
        all_augmented = []

        # 1. Disfluency
        print("--- 1/5: Disfluency injection ---")
        dis = augment_disfluency(examples, ratio=0.35, seed=args.seed)
        print(f"  Generated {len(dis)} disfluent variants\n")
        all_augmented.extend(dis)

        # 2. ASR noise
        print("--- 2/5: ASR noise simulation ---")
        asr = augment_asr_noise(examples, ratio=0.25, seed=args.seed + 1)
        print(f"  Generated {len(asr)} ASR-noisy variants\n")
        all_augmented.extend(asr)

        # 3. JSON shuffle
        print("--- 3/5: JSON key shuffling ---")
        jsn = augment_json_shuffle(examples, variants=2, seed=args.seed + 2)
        print(f"  Generated {len(jsn)} key-shuffled variants\n")
        all_augmented.extend(jsn)

        # 4. Paraphrase (API)
        if not args.skip_api:
            print("--- 4/5: LLM paraphrasing ---")
            para = augment_paraphrase(examples, config, variants=3,
                                       batch_size=15, count=10,
                                       seed=args.seed + 3)
            print(f"  Generated {len(para)} paraphrased variants\n")
            all_augmented.extend(para)
        else:
            print("--- 4/5: LLM paraphrasing SKIPPED (--skip-api) ---\n")

        # 5. Hard negatives (API)
        if not args.skip_api:
            print("--- 5/5: Hard negatives ---")
            hard = augment_hard_negatives(examples, config, count=10,
                                           seed=args.seed + 4)
            print(f"  Generated {len(hard)} hard negatives\n")
            all_augmented.extend(hard)
        else:
            print("--- 5/5: Hard negatives SKIPPED (--skip-api) ---\n")

        augmented = all_augmented

    # Category breakdown
    cats = defaultdict(int)
    aug_types = defaultdict(int)
    for ex in augmented:
        cats[classify_example(ex)] += 1
        aug_types[ex.get("augmentation", "unknown")] += 1

    print(f"\n--- Summary ---")
    print(f"Total augmented: {len(augmented)}")
    print(f"By category: {dict(cats)}")
    print(f"By type: {dict(aug_types)}")

    if args.dry_run:
        print("\nDRY RUN — no files saved")
        # Show a few samples
        print("\nSample augmented examples:")
        for ex in augmented[:5]:
            print(f"  [{ex.get('augmentation', '?')}] "
                  f'"{ex["user_input"][:80]}..."')
        return

    # Save
    path = save_augmented(augmented, output_dir,
                          args.mode if args.mode != "all" else "all")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()

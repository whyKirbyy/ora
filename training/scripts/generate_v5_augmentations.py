#!/usr/bin/env python3
"""Generate v5 augmented training data from existing training examples.

Offline augmentation pipeline — NO API calls. Transforms existing data to improve
model robustness, calibration, and response quality.

Augmentations:
1. Function masking (Hammer-style) — force description-based learning
2. Disfluent speech — realistic ASR input noise
3. Conversation say-field audit — trim verbose responses
4. R-Tuning refusal data — calibrated uncertainty
5. Response diversity — varied conversation patterns
6. Dolly factual QA removal — remove passage-based QA

Usage:
    python scripts/generate_v5_augmentations.py --input final/train.jsonl --output generated_v5/
"""

import argparse
import copy
import json
import random
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent

# Load condensed system prompts
TOOL_PROMPT = (TRAINING_DIR / "prompts" / "tool_system_condensed.txt").read_text()
DEVICE_PROMPT = (TRAINING_DIR / "prompts" / "agentic_system_condensed.txt").read_text()
CONVO_PROMPT = (TRAINING_DIR / "prompts" / "conversation_system_condensed.txt").read_text()

random.seed(42)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def save_jsonl(examples: list[dict], path: Path) -> None:
    """Save a list of dicts to a JSONL file."""
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def classify_example(ex: dict) -> str:
    """Classify an example as 'tool', 'device', or 'conversation'."""
    sys_val = ex["conversations"][0]["value"]
    if "tool command parser" in sys_val:
        return "tool"
    elif "smart home command parser" in sys_val:
        return "device"
    else:
        return "conversation"


def make_example(system: str, user: str, assistant: str) -> dict:
    """Create a ShareGPT format example."""
    return {
        "conversations": [
            {"from": "system", "value": system},
            {"from": "human", "value": user},
            {"from": "gpt", "value": assistant if isinstance(assistant, str)
             else json.dumps(assistant, separators=(",", ":"))},
        ]
    }


def convo_json(say: str, question: str = None,
               cont: bool = False, cancelled: bool = False) -> str:
    return json.dumps({
        "say": say, "question": question,
        "continue_conversation": cont, "cancelled": cancelled,
    }, separators=(",", ":"))


# ═══════════════════════════════════════════════════════════════════════════
# 1. FUNCTION MASKING (Hammer-style)
# ═══════════════════════════════════════════════════════════════════════════

# Mapping from real tool names → masked names
TOOL_MASK_MAP = {
    "calculator": "tool_A",
    "timer": "tool_B",
    "alarm": "tool_C",
    "unit_converter": "tool_D",
    "list_timers": "tool_E",
    "list_alarms": "tool_F",
    "cancel_scheduled": "tool_G",
    "tool_help": "tool_H",
    "weather": "tool_I",
    "music_player": "tool_J",
    "reminder": "tool_K",
    "dictionary": "tool_L",
    "translator": "tool_M",
    "note_taker": "tool_N",
}

# Mapping from real device names → masked names
DEVICE_MASK_MAP = {
    "living_room_lights": "device_1",
    "bedroom_lights": "device_2",
    "kitchen_lights": "device_3",
    "bathroom_lights": "device_4",
    "hallway_lights": "device_5",
    "living_room_fan": "device_6",
    "bedroom_fan": "device_7",
    "kitchen_fan": "device_8",
    "thermostat": "device_9",
    "living_room_ac": "device_10",
    "bedroom_ac": "device_11",
    "tv": "device_12",
    "speakers": "device_13",
    "front_door_lock": "device_14",
    "garage_door": "device_15",
    "fridge": "device_16",
    "oven": "device_17",
    "coffee_maker": "device_18",
    # Novel devices from v4
    "pool_heater": "device_19",
    "robot_vacuum": "device_20",
    "smart_blinds": "device_21",
    "sprinkler_system": "device_22",
    "dehumidifier": "device_23",
    "smart_doorbell": "device_24",
    "air_purifier": "device_25",
}


def _mask_text(text: str, mapping: dict[str, str]) -> str:
    """Replace all occurrences of keys with values in text.

    Sorts keys by length (longest first) to avoid partial replacements.
    """
    result = text
    for real_name, masked_name in sorted(mapping.items(),
                                         key=lambda x: len(x[0]),
                                         reverse=True):
        result = result.replace(real_name, masked_name)
    return result


def apply_function_masking(examples: list[dict],
                           mask_ratio: float = 0.3) -> list[dict]:
    """Mask tool/device names to force description-based learning.

    For ~mask_ratio of tool_calls and device_commands examples:
    - Replace specific tool names with generic ones
    - Replace device names with generic ones
    - Update system prompt tool/device list to use masked names
    - Keep expected output using masked names
    """
    masked_examples = []

    tool_examples = [ex for ex in examples if classify_example(ex) == "tool"]
    device_examples = [ex for ex in examples
                       if classify_example(ex) == "device"]

    # Select candidates
    n_tool = max(1, int(len(tool_examples) * mask_ratio))
    n_device = max(1, int(len(device_examples) * mask_ratio))

    tool_candidates = random.sample(tool_examples,
                                    min(n_tool, len(tool_examples)))
    device_candidates = random.sample(device_examples,
                                      min(n_device, len(device_examples)))

    # Mask tool examples
    for ex in tool_candidates:
        new_ex = copy.deepcopy(ex)
        # Mask system prompt
        new_ex["conversations"][0]["value"] = _mask_text(
            new_ex["conversations"][0]["value"], TOOL_MASK_MAP)
        # Mask assistant output (JSON with tool names)
        new_ex["conversations"][2]["value"] = _mask_text(
            new_ex["conversations"][2]["value"], TOOL_MASK_MAP)
        # Human input stays as-is (natural language — no tool names)
        masked_examples.append(new_ex)

    # Mask device examples
    for ex in device_candidates:
        new_ex = copy.deepcopy(ex)
        # Mask system prompt
        new_ex["conversations"][0]["value"] = _mask_text(
            new_ex["conversations"][0]["value"], DEVICE_MASK_MAP)
        # Mask assistant output (JSON with device names)
        new_ex["conversations"][2]["value"] = _mask_text(
            new_ex["conversations"][2]["value"], DEVICE_MASK_MAP)
        # Human input: mask device names that appear in natural language
        # (e.g., "turn on the living room lights" should become
        #  "turn on the device_1")
        # Only mask if the human text contains actual device identifiers
        human_text = new_ex["conversations"][1]["value"]
        # Map natural language room references to their device masks
        # We do a light pass: only replace exact device_id strings if present
        new_ex["conversations"][1]["value"] = _mask_text(
            human_text, DEVICE_MASK_MAP)
        masked_examples.append(new_ex)

    return masked_examples


# ═══════════════════════════════════════════════════════════════════════════
# 2. DISFLUENT SPEECH AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

# Filler insertions — (pattern, weight)
FILLERS = ["uh", "um", "well", "so", "like", "you know", "hmm", "er",
           "I mean", "basically"]

# Self-correction templates
SELF_CORRECTIONS = [
    # "verb the X" → "verb the... no wait, verb2 the X"
    (r"(turn on|turn off|set|start|stop) (the .+)",
     ["{0}... no wait, {alt} {1}",
      "{0} the... actually, {alt} {1}"]),
]

# Restart templates
RESTARTS = [
    # "set a timer for X" → "set the— set a timer for X"
    (r"(set )(a |the |)(timer|alarm|)",
     "set the— set {1}{2}"),
]


def _insert_filler(text: str) -> str:
    """Insert a random filler word at a natural position."""
    words = text.split()
    if len(words) < 3:
        # Prepend filler
        filler = random.choice(FILLERS[:6])  # lighter fillers for short inputs
        return f"{filler}, {text}"

    # Insert after first 1-3 words
    pos = random.randint(1, min(3, len(words) - 1))
    filler = random.choice(FILLERS)
    words.insert(pos, filler + ",")
    return " ".join(words)


def _add_self_correction(text: str) -> str:
    """Add a self-correction to the text."""
    lower = text.lower()

    # "turn on" ↔ "turn off" swap for correction
    if "turn on" in lower:
        return text.replace("turn on", "turn off the... no wait, turn on", 1)
    elif "turn off" in lower:
        return text.replace("turn off", "turn on the... no wait, turn off", 1)

    # Generic correction: repeat the start
    words = text.split()
    if len(words) >= 4:
        restart_len = random.randint(1, min(3, len(words) - 1))
        restart = " ".join(words[:restart_len])
        return f"{restart}— {text}"

    return text


def _add_hesitation(text: str) -> str:
    """Add a hesitation pattern."""
    words = text.split()
    if len(words) < 3:
        return f"can you, uh, {text}"

    # Insert "uh" or "um" between verb and object
    pos = random.randint(1, min(3, len(words) - 1))
    filler = random.choice(["uh,", "um,", "uh", "um"])
    words.insert(pos, filler)
    return " ".join(words)


def _add_asr_artifact(text: str) -> str:
    """Add ASR-style artifacts: dropped articles, lowercase, no punctuation."""
    result = text.lower()
    # Drop articles randomly
    for article in [" the ", " a ", " an "]:
        if article in result and random.random() < 0.5:
            result = result.replace(article, " ", 1)
    # Drop trailing punctuation
    result = result.rstrip("?!.")
    return result


def _add_incomplete_restart(text: str) -> str:
    """Add an incomplete restart: 'set the— set a timer for 5 minutes'."""
    words = text.split()
    if len(words) < 3:
        return text
    restart_len = random.randint(1, min(2, len(words) - 1))
    restart = " ".join(words[:restart_len])
    return f"{restart}— {text}"


def add_disfluency(examples: list[dict],
                   augment_ratio: float = 0.3) -> list[dict]:
    """Add realistic speech disfluencies to ~augment_ratio of examples.

    Modifies user input with fillers, corrections, hesitations, ASR artifacts.
    Keeps the expected output UNCHANGED.
    """
    augmented = []

    # Apply to all example types (tool, device, conversation)
    n = max(1, int(len(examples) * augment_ratio))
    candidates = random.sample(examples, min(n, len(examples)))

    # Augmentation strategies with weights
    strategies = [
        (_insert_filler, 0.30),
        (_add_self_correction, 0.15),
        (_add_hesitation, 0.20),
        (_add_asr_artifact, 0.20),
        (_add_incomplete_restart, 0.15),
    ]
    strategy_fns = [s[0] for s in strategies]
    strategy_weights = [s[1] for s in strategies]

    for ex in candidates:
        new_ex = copy.deepcopy(ex)
        human_text = new_ex["conversations"][1]["value"]

        # Skip examples with context blocks (Dolly) — they aren't speech
        if "Context:" in human_text or len(human_text) > 200:
            continue

        # Pick a strategy
        strategy = random.choices(strategy_fns, weights=strategy_weights, k=1)[0]
        new_text = strategy(human_text)

        # Ensure we actually changed something
        if new_text != human_text:
            new_ex["conversations"][1]["value"] = new_text
            augmented.append(new_ex)

    return augmented


# ═══════════════════════════════════════════════════════════════════════════
# 3. CONVERSATION 'say' FIELD AUDIT & FIX
# ═══════════════════════════════════════════════════════════════════════════

def _truncate_say(say: str, max_words: int) -> str:
    """Truncate say field to max_words, ending at a sentence boundary."""
    words = say.split()
    if len(words) <= max_words:
        return say

    # Try to cut at sentence boundary within budget
    truncated = " ".join(words[:max_words])

    # Find the last sentence boundary
    for sep in [". ", "! ", "? ", ".\n", "!\n", "?\n"]:
        last_sep = truncated.rfind(sep)
        if last_sep > len(truncated) * 0.4:  # keep at least 40%
            return truncated[:last_sep + 1].strip()

    # No good boundary — hard cut at max_words
    return truncated.rstrip(",;: ") + "."


def audit_conversation_length(examples: list[dict],
                              max_words: int = 30
                              ) -> tuple[list[dict], dict]:
    """Audit and fix conversation examples with overly long 'say' fields.

    Returns:
        (fixed_examples, audit_report)
    """
    fixed = []
    report = {
        "total_conversation": 0,
        "over_limit": 0,
        "trimmed": 0,
        "skipped_parse_error": 0,
        "word_count_before": [],
        "word_count_after": [],
    }

    for ex in examples:
        if classify_example(ex) != "conversation":
            continue

        report["total_conversation"] += 1

        try:
            gpt_val = json.loads(ex["conversations"][2]["value"])
        except (json.JSONDecodeError, KeyError):
            report["skipped_parse_error"] += 1
            continue

        if "say" not in gpt_val:
            continue

        say = gpt_val["say"]
        wc = len(say.split())

        if wc <= max_words:
            continue

        report["over_limit"] += 1
        report["word_count_before"].append(wc)

        # Truncate
        new_say = _truncate_say(say, max_words)
        new_wc = len(new_say.split())
        report["word_count_after"].append(new_wc)

        if new_wc < wc:
            new_ex = copy.deepcopy(ex)
            gpt_val["say"] = new_say
            new_ex["conversations"][2]["value"] = json.dumps(
                gpt_val, separators=(",", ":"))
            fixed.append(new_ex)
            report["trimmed"] += 1

    # Summary stats
    if report["word_count_before"]:
        report["avg_before"] = round(
            sum(report["word_count_before"]) / len(report["word_count_before"]),
            1)
        report["avg_after"] = round(
            sum(report["word_count_after"]) / len(report["word_count_after"]),
            1)
    else:
        report["avg_before"] = 0
        report["avg_after"] = 0

    # Clean up large lists from report for printing
    del report["word_count_before"]
    del report["word_count_after"]

    return fixed, report


# ═══════════════════════════════════════════════════════════════════════════
# 4. R-TUNING REFUSAL DATA GENERATION
# ═══════════════════════════════════════════════════════════════════════════

# Refusal phrasings (at least 10 variants)
REFUSAL_PHRASINGS = [
    "I'm not sure about that. I'm best at helping with timers, alarms, calculations, and your smart home devices.",
    "That's outside my area of expertise. I'm designed for smart home control, timers, alarms, and quick calculations.",
    "I don't have reliable information on that. I can help with your devices, timers, alarms, or calculations though.",
    "I'd rather not guess on that one. My strengths are smart home controls, timers, alarms, and math.",
    "Honestly, I'm not confident enough to answer that accurately. I'm better with device control, timers, and calculations.",
    "That's not something I can answer reliably. Want me to help with a timer, alarm, or your devices instead?",
    "I don't want to give you wrong information on that. I'm most helpful with smart home tasks and quick calculations.",
    "I'm not the best source for that kind of question. My wheelhouse is timers, alarms, device control, and unit conversions.",
    "I could guess, but I'd probably get it wrong. I'm much better at setting timers, controlling devices, and doing math.",
    "That's a great question, but not one I can answer confidently. I'm built for smart home control and everyday tools.",
    "I wouldn't want to steer you wrong. My reliable skills are timers, alarms, calculations, and home automation.",
    "I'm not equipped to answer that accurately. Try me with a timer, alarm, device command, or calculation!",
]

# Follow-up questions for refusals
REFUSAL_FOLLOWUPS = [
    "Is there something I can help you with?",
    "Can I help with something else?",
    "Would you like help with a timer, alarm, or device instead?",
    "What else can I do for you?",
    "Anything else I can help with?",
    None,  # Sometimes no follow-up
    None,
]

# Factual questions the model should refuse (organized by domain)
FACTUAL_QUESTIONS = {
    "history": [
        "What year was the Magna Carta signed?",
        "Who was the first emperor of China?",
        "When did the Roman Empire fall?",
        "What year did World War I start?",
        "Who assassinated Abraham Lincoln?",
        "What caused the French Revolution?",
        "When was the Berlin Wall torn down?",
        "Who was the first person to circumnavigate the globe?",
        "What treaty ended the Thirty Years War?",
        "When did the Ottoman Empire collapse?",
        "What year was the Declaration of Independence signed?",
        "Who founded the Mongol Empire?",
        "When was the printing press invented?",
        "What civilization built Machu Picchu?",
    ],
    "science": [
        "What is the speed of light in meters per second?",
        "How many chromosomes do humans have?",
        "What is the atomic number of gold?",
        "What is the half-life of carbon-14?",
        "Who discovered penicillin?",
        "What is the chemical formula for sulfuric acid?",
        "How far is the Sun from Earth in miles?",
        "What is the boiling point of mercury?",
        "How many moons does Jupiter have?",
        "What is the pH of pure water?",
        "Who proposed the theory of general relativity?",
        "What is the molecular weight of glucose?",
    ],
    "geography": [
        "What is the population of Tokyo?",
        "What is the longest river in South America?",
        "How tall is Mount Kilimanjaro?",
        "What is the smallest country in the world?",
        "What is the deepest lake in the world?",
        "How many islands make up the Philippines?",
        "What is the capital of Myanmar?",
        "What is the driest desert on Earth?",
        "How long is the Great Wall of China?",
        "What country has the most time zones?",
        "What is the highest waterfall in the world?",
        "What is the population of Iceland?",
    ],
    "pop_culture": [
        "Who directed The Godfather?",
        "What year was the first iPhone released?",
        "Who wrote the Harry Potter series?",
        "What band recorded Abbey Road?",
        "Who played James Bond first?",
        "What year did Friends premiere?",
        "Who won the Academy Award for Best Picture in 2020?",
        "What was the first video game ever made?",
        "Who created Mickey Mouse?",
        "What year was Minecraft released?",
        "Who sang Bohemian Rhapsody?",
        "What was the highest-grossing film of the 1990s?",
    ],
    "sports": [
        "Who holds the record for most Olympic gold medals?",
        "What year was the first World Cup held?",
        "Who has the most home runs in MLB history?",
        "What country has won the most FIFA World Cups?",
        "Who holds the 100m sprint world record?",
        "What year were the first modern Olympics held?",
        "Who has the most Grand Slam tennis titles?",
        "What is the longest tennis match ever played?",
        "Who scored the most goals in a single World Cup?",
        "What team has won the most Super Bowls?",
    ],
    "politics": [
        "Who was the first female prime minister of the UK?",
        "How many members are in the US Senate?",
        "What year did the United Nations form?",
        "Who was the youngest US president?",
        "How many countries are in the European Union?",
        "What is the oldest parliament in the world?",
        "Who was the last czar of Russia?",
        "What year was NATO founded?",
        "Who was the first secretary-general of the UN?",
    ],
    "medicine": [
        "What is the normal resting heart rate for adults?",
        "How many bones are in the adult human body?",
        "What blood type is the universal donor?",
        "What is the largest organ in the human body?",
        "How many teeth does an adult human have?",
        "What causes type 1 diabetes?",
        "What is the normal blood pressure range?",
        "How long does it take for a broken bone to heal?",
        "What is the rarest blood type?",
    ],
}


def generate_refusal_data(n: int = 200) -> list[dict]:
    """Generate examples where Ora correctly refuses factual questions.

    Uses conversation_system_condensed prompt. Varies refusal wording
    across 10+ phrasings. Covers history, science, geography, pop culture,
    sports, politics, medicine.
    """
    examples = []

    # Flatten all questions
    all_questions = []
    for domain, questions in FACTUAL_QUESTIONS.items():
        for q in questions:
            all_questions.append((domain, q))

    # Shuffle and cycle to reach n
    random.shuffle(all_questions)

    for i in range(n):
        domain, question = all_questions[i % len(all_questions)]
        refusal = random.choice(REFUSAL_PHRASINGS)
        followup = random.choice(REFUSAL_FOLLOWUPS)
        cont = followup is not None

        examples.append(make_example(
            CONVO_PROMPT, question,
            convo_json(refusal, question=followup, cont=cont)
        ))

    return examples


# ═══════════════════════════════════════════════════════════════════════════
# 5. RESPONSE DIVERSITY AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

# Pattern → variant responses (keeping same structural fields)
GREETING_VARIANTS = [
    "Hello!", "Hi there!", "Hey!", "Good to hear from you!",
    "Hello! How can I help?", "Hey there!", "Hi! What can I do for you?",
    "Hello! What's up?", "Hey, what's on your mind?",
]

FAREWELL_VARIANTS = [
    "Goodbye!", "See you later!", "Take care!", "Bye!",
    "Have a great day!", "Catch you later!", "See you!",
    "Talk to you later!", "Bye bye!",
]

ACKNOWLEDGMENT_VARIANTS = [
    "You're welcome!", "Happy to help!", "Anytime!", "No problem!",
    "Glad I could help!", "Of course!", "Sure thing!",
    "My pleasure!", "You got it!",
]

POSITIVE_VARIANTS = [
    "Alright, have a great day!", "Sounds good! Have a nice day!",
    "Sure thing! Take care!", "Okay, enjoy your day!",
    "Great, talk to you later!", "All good! Have a great one!",
]

# Detection patterns → variant sets
DIVERSITY_PATTERNS = [
    # (regex to match say field, variant list, fields to keep)
    (r"^(hi|hello|hey)[\s!.,]*$",
     GREETING_VARIANTS),
    (r"^(bye|goodbye|see you|take care)[\s!.,]*$",
     FAREWELL_VARIANTS),
    (r"^(you'?re welcome|no problem|happy to help|glad|anytime)[\s!.,]*",
     ACKNOWLEDGMENT_VARIANTS),
    (r"^(alright|okay|sure|sounds good).*(great|nice|good) (day|one)[\s!.,]*$",
     POSITIVE_VARIANTS),
]


def add_response_diversity(examples: list[dict]) -> list[dict]:
    """Create variant responses for common conversation patterns.

    For greetings, farewells, and acknowledgments, generates 3-5 variants
    per pattern. Keeps structural fields (question, continue_conversation,
    cancelled) the same.
    """
    diverse = []

    for ex in examples:
        if classify_example(ex) != "conversation":
            continue

        try:
            gpt_val = json.loads(ex["conversations"][2]["value"])
        except (json.JSONDecodeError, KeyError):
            continue

        if "say" not in gpt_val:
            continue

        say = gpt_val["say"].strip()

        for pattern, variants in DIVERSITY_PATTERNS:
            if re.match(pattern, say, re.IGNORECASE):
                # Pick 3-5 variants (excluding the original if present)
                available = [v for v in variants if v.lower() != say.lower()]
                n_variants = min(random.randint(3, 5), len(available))
                chosen = random.sample(available, n_variants)

                for variant in chosen:
                    new_ex = copy.deepcopy(ex)
                    gpt_val_copy = copy.deepcopy(gpt_val)
                    gpt_val_copy["say"] = variant
                    new_ex["conversations"][2]["value"] = json.dumps(
                        gpt_val_copy, separators=(",", ":"))
                    diverse.append(new_ex)

                break  # Only match first pattern

    return diverse


# ═══════════════════════════════════════════════════════════════════════════
# 6. DOLLY FACTUAL QA REMOVAL
# ═══════════════════════════════════════════════════════════════════════════

# Heuristic keywords that suggest factual QA from Dolly/Wikipedia passages
FACTUAL_INDICATORS = [
    # Passage-based patterns
    r"Context:",
    r"According to the (?:passage|text|article|paragraph)",
    r"Based on the (?:passage|text|above|information)",
    r"From the (?:passage|text|article)",
    r"The (?:passage|text|article) (?:states|mentions|describes|explains)",
]

FACTUAL_SAY_INDICATORS = [
    # Factual claims about specific entities (patterns in the response)
    r"was (?:born|founded|established|created|invented|discovered) in \d{3,4}",
    r"is (?:a |an )?(?:city|country|island|species|protein|compound|element)",
    r"is located in",
    r"has a population of",
    r"was (?:a |an )?(?:king|queen|emperor|president|prime minister|general)",
    r"is (?:the |a )?(?:capital|largest|smallest|highest|deepest|longest)",
]


def remove_dolly_factual_qa(examples: list[dict]
                            ) -> tuple[list[dict], list[dict]]:
    """Identify and remove conversation examples that are factual QA from Dolly.

    Heuristics:
    - User input contains "Context:" (passage-based)
    - User input is very long (>100 words, likely a passage)
    - Response contains specific factual claims about entities

    Returns:
        (kept_examples, removed_examples)
    """
    kept = []
    removed = []

    for ex in examples:
        if classify_example(ex) != "conversation":
            kept.append(ex)
            continue

        human = ex["conversations"][1]["value"]
        is_dolly = False

        # Check 1: "Context:" in input
        if "Context:" in human:
            is_dolly = True

        # Check 2: Very long input (>100 words) — likely a passage
        if not is_dolly and len(human.split()) > 100:
            is_dolly = True

        # Check 3: Input matches passage-based patterns
        if not is_dolly:
            for pattern in FACTUAL_INDICATORS:
                if re.search(pattern, human, re.IGNORECASE):
                    is_dolly = True
                    break

        # Check 4: Response contains specific factual claims
        # (only if the system prompt is the simple Dolly-style one)
        if not is_dolly:
            sys_val = ex["conversations"][0]["value"]
            if "helpful, concise assistant" in sys_val:
                try:
                    gpt_val = json.loads(ex["conversations"][2]["value"])
                    say = gpt_val.get("say", "")
                    matches = 0
                    for pattern in FACTUAL_SAY_INDICATORS:
                        if re.search(pattern, say, re.IGNORECASE):
                            matches += 1
                    if matches >= 2:
                        is_dolly = True
                except (json.JSONDecodeError, KeyError):
                    pass

        if is_dolly:
            removed.append(ex)
        else:
            kept.append(ex)

    return kept, removed


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Generate v5 augmented training data")
    parser.add_argument("--input", type=str, default="final/train.jsonl",
                        help="Input JSONL file (relative to training dir)")
    parser.add_argument("--output", type=str, default="generated_v5/",
                        help="Output directory (relative to training dir)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    input_path = TRAINING_DIR / args.input
    output_dir = TRAINING_DIR / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading training data from {input_path}...")
    all_examples = load_jsonl(input_path)
    print(f"  Loaded {len(all_examples)} examples")

    # Classify
    counts = {"tool": 0, "device": 0, "conversation": 0}
    for ex in all_examples:
        counts[classify_example(ex)] += 1
    print(f"  Types: {counts}")
    print()

    # ─── 1. Function Masking ───
    print("1. Function Masking (Hammer-style)...")
    masked = apply_function_masking(all_examples, mask_ratio=0.3)
    save_jsonl(masked, output_dir / "function_masked.jsonl")
    print(f"   → {len(masked)} masked examples")

    # ─── 2. Disfluent Speech ───
    print("2. Disfluent Speech Augmentation...")
    disfluent = add_disfluency(all_examples, augment_ratio=0.3)
    save_jsonl(disfluent, output_dir / "disfluent_augmented.jsonl")
    print(f"   → {len(disfluent)} disfluent examples")

    # ─── 3. Conversation Say Audit ───
    print("3. Conversation 'say' Field Audit...")
    trimmed, audit_report = audit_conversation_length(all_examples,
                                                      max_words=30)
    save_jsonl(trimmed, output_dir / "conversation_trimmed.jsonl")
    print(f"   → {len(trimmed)} trimmed examples")
    print(f"   Report: {json.dumps(audit_report, indent=2)}")

    # ─── 4. R-Tuning Refusal Data ───
    print("4. R-Tuning Refusal Data...")
    refusals = generate_refusal_data(n=200)
    save_jsonl(refusals, output_dir / "refusal_data.jsonl")
    print(f"   → {len(refusals)} refusal examples")

    # ─── 5. Response Diversity ───
    print("5. Response Diversity Augmentation...")
    diverse = add_response_diversity(all_examples)
    save_jsonl(diverse, output_dir / "response_diversity.jsonl")
    print(f"   → {len(diverse)} diversity variants")

    # ─── 6. Dolly Factual QA Removal ───
    print("6. Dolly Factual QA Removal...")
    kept, removed = remove_dolly_factual_qa(all_examples)
    save_jsonl(removed, output_dir / "dolly_removed.jsonl")
    print(f"   → {len(removed)} removed, {len(kept)} kept")

    # ─── Summary ───
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Input:                    {len(all_examples)} examples")
    print(f"  Function masked:          {len(masked)}")
    print(f"  Disfluent augmented:      {len(disfluent)}")
    print(f"  Conversation trimmed:     {len(trimmed)}")
    print(f"  Refusal data:             {len(refusals)}")
    print(f"  Response diversity:       {len(diverse)}")
    print(f"  Dolly QA removed:         {len(removed)}")
    print(f"  Output directory:         {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

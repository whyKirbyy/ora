#!/usr/bin/env python3
"""Generate behavioral training data for v6 fine-tuning via GLM-4.7.

Teaches 8 core behavioral principles:
1. "When in doubt, ask" — clarification over guessing
2. "Keep the conversation alive" — follow-ups + continue_conversation
3. "Implicit confirmation" — echo actions in speak field
4. "Cancel disambiguation" — cancel device vs cancel request
5. "Graceful limits" — redirect to capabilities
6. "Complaint-to-action" — infer corrective action from complaint
7. "Progressive error recovery" — escalating error messages
8. "Response variety" — varied acknowledgments, natural phrasing

Uses GLM-4.7 via Z.ai coding API. Each principle gets 1-3 API calls
generating 15-25 examples each, totaling ~250-300 examples.

Usage:
    export ZHIPU_API_KEY='...'
    python scripts/generate_v6_behavioral.py
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import requests
import yaml

SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = TRAINING_DIR / "generated_v6"
CONFIG_PATH = TRAINING_DIR / "config.yaml"

# Load condensed system prompts
TOOL_PROMPT = (TRAINING_DIR / "prompts" / "tool_system_condensed.txt").read_text()
DEVICE_PROMPT = (TRAINING_DIR / "prompts" / "agentic_system_condensed.txt").read_text()
CONVO_PROMPT = (TRAINING_DIR / "prompts" / "conversation_system_condensed.txt").read_text()


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def call_glm(config: dict, system_prompt: str, user_prompt: str) -> str:
    """Call GLM-4.7 API and return response text."""
    api_key = os.environ.get("ZHIPU_API_KEY")
    if not api_key:
        print("ERROR: ZHIPU_API_KEY not set")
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
        "temperature": config["generation"]["temperature"],
        "max_tokens": config["generation"]["max_tokens"],
        "thinking": {"type": "disabled"},
    }

    print(f"  Calling {config['api']['model']}...")
    start = time.time()

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(f"  HTTP error: {e} | {response.text[:300]}")
        return ""
    except requests.exceptions.RequestException as e:
        print(f"  Request error: {e}")
        return ""

    elapsed = time.time() - start
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    print(f"  Got response in {elapsed:.1f}s ({usage.get('completion_tokens', '?')} tokens)")
    return content


def parse_jsonl_from_response(raw: str) -> list[dict]:
    """Extract JSONL examples from GLM response text."""
    examples = []
    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        # Try to parse as JSON
        try:
            obj = json.loads(line)
            if "conversations" in obj:
                examples.append(obj)
        except json.JSONDecodeError:
            # Try to find JSON in the line
            start = line.find("{")
            if start >= 0:
                try:
                    obj = json.loads(line[start:])
                    if "conversations" in obj:
                        examples.append(obj)
                except json.JSONDecodeError:
                    pass
    return examples


def save_examples(examples: list[dict], filename: str):
    """Save examples to JSONL file."""
    path = OUTPUT_DIR / filename
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"  Saved {len(examples)} examples to {path.name}")


# ═══════════════════════════════════════════════════════════════════
# GLM GENERATION SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════════

GLM_SYSTEM = """You are a training data generator for a voice assistant called Ora.
Ora runs on a local device and controls smart home devices + provides tools like timers, alarms, calculators.

You generate training examples in ShareGPT JSONL format. Each line must be valid JSON:
{"conversations": [{"from": "system", "value": "<system_prompt>"}, {"from": "human", "value": "<user_input>"}, {"from": "gpt", "value": "<json_output>"}]}

CRITICAL RULES:
- The "gpt" value must be a VALID JSON STRING (the assistant's JSON output, serialized as a string)
- Output ONLY JSONL lines, no commentary, no markdown, no explanations
- Use compact JSON (no spaces after colons/commas) for the gpt value
- Each line must be independently parseable as JSON
- Vary user inputs: casual, formal, disfluent, terse, verbose, with typos
- User inputs should sound like real voice-to-text transcriptions"""


# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 1: "When in doubt, ask"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_1_PROMPTS = [
    # Batch 1: Device ambiguity
    f"""Generate 20 training examples for a smart home voice assistant where the user's request is AMBIGUOUS and the assistant should ASK for clarification instead of guessing.

The system prompt for all examples is (use this EXACT text, no changes):
{DEVICE_PROMPT}

Categories of ambiguity:
1. Missing device target: "Set the temperature" (which device? thermostat, oven, AC?)
2. Missing value: "Preheat the oven" (what temperature?)
3. Multiple matching devices: "Turn off the AC" (living_room_ac or bedroom_ac?)
4. Ambiguous intent: "Set the lights" (on? off? brightness? color?)
5. Missing room: "Dim the lights" (which room's lights?)

The JSON output format for device commands:
{{"status":"needs_info","actions":[{{"device":"device_id","property":"prop","value":null}}],"missing":"actions[0].value","question":"What temperature would you like?","scene":null}}

KEY: status MUST be "needs_info" when the value is ambiguous. NEVER guess temperatures, brightness levels, or which device. The question field must ask a natural, specific clarifying question.

Generate 20 diverse examples with varied phrasing (casual, formal, disfluent). Output as JSONL only.""",

    # Batch 2: Tool ambiguity
    f"""Generate 15 training examples where the user's tool request is AMBIGUOUS and the assistant should ASK for clarification.

The system prompt for all examples is (use this EXACT text):
{TOOL_PROMPT}

Categories:
1. Missing duration: "Set a timer" (how long?)
2. Missing time: "Set an alarm" (what time?)
3. Missing expression: "Calculate something" (what expression?)
4. Missing units: "Convert 100" (from what to what?)
5. Ambiguous tool: "Help me with the timer" (tool_help about timer, or set a timer?)
6. Missing cancel target: "Cancel it" (which timer/alarm?)

The JSON output format:
{{"status":"needs_info","tool":"timer","params":{{}},"missing":"duration","question":"How long should the timer be?","speak":null,"options":null}}

KEY: status MUST be "needs_info". The question must be natural and specific. NEVER invent values.

Generate 15 diverse examples. Output as JSONL only.""",

    # Batch 3: Contrastive pairs — ask vs act
    f"""Generate 15 CONTRASTIVE pairs showing when to ASK vs when to ACT.

For each pair, generate TWO examples with similar phrasing but different completeness:
- Version A: Incomplete request → status "needs_info" with clarifying question
- Version B: Complete request → status "complete" with the action

Use this system prompt for device examples:
{DEVICE_PROMPT}

Use this system prompt for tool examples:
{TOOL_PROMPT}

Examples of pairs:
- "Preheat the oven" (needs_info: what temp?) vs "Preheat the oven to 180" (complete)
- "Set a timer" (needs_info: how long?) vs "Set a timer for 5 minutes" (complete)
- "Turn on the AC" (needs_info: which AC?) vs "Turn on the bedroom AC" (complete)
- "Dim the lights" (needs_info: which lights? what level?) vs "Dim the living room lights to 40" (complete)
- "Lock up" (complete: lock door + close garage) vs "Lock something" (needs_info: what?)

Generate 15 pairs (30 examples total). Vary the phrasing. Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 2: "Keep the conversation alive"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_2_PROMPTS = [
    # Batch 1: Social/casual → continue_conversation=true + follow-up
    f"""Generate 25 conversation training examples where the user is being CASUAL/SOCIAL and the assistant should keep the conversation going.

The system prompt for all examples is (use this EXACT text):
{CONVO_PROMPT}

The JSON output format:
{{"say":"response text","question":"follow-up question","continue_conversation":true,"cancelled":false}}

RULES:
- continue_conversation MUST be true for all these examples
- question MUST contain a natural follow-up question (NEVER null)
- The say field should be 1-3 sentences (voice output, keep it brief)
- Vary the follow-up style: "Want to hear another?", "Anything else?", "What do you think?", "Shall I tell you more?"

Categories:
1. Entertainment requests: "Tell me a joke", "I'm bored", "Entertain me", "Fun fact"
2. Trivia/curiosity: "What's the tallest building?", "How far is the moon?", "Why is the sky blue?"
3. Open-ended questions: "What should I cook tonight?", "Any movie suggestions?", "What's a good book?"
4. Casual chat: "How's it going?", "What do you think about AI?", "Know any good songs?"
5. Philosophical: "What's the meaning of life?", "Why do people dream?", "Is time travel possible?"

Generate 25 diverse examples. Output as JSONL only.""",

    # Batch 2: Conversation endings → continue_conversation=false
    f"""Generate 15 conversation examples where the user is ENDING the conversation and the assistant should close gracefully.

The system prompt for all examples is:
{CONVO_PROMPT}

The JSON output format:
{{"say":"goodbye text","question":null,"continue_conversation":false,"cancelled":false}}

RULES:
- continue_conversation MUST be false
- question MUST be null (don't ask follow-ups when user is leaving)
- The say field should be brief and warm (1 sentence max)
- cancelled should be false (these are natural endings, not cancellations)

Categories:
1. Explicit goodbye: "Bye!", "See you later", "Goodnight", "I'm done"
2. Gratitude + goodbye: "Thanks, bye!", "That was helpful, thanks!", "Appreciate it, see ya"
3. Dismissal: "That's all", "I'm good", "No more questions", "All done"
4. Satisfied ending: "Perfect, thanks!", "That's exactly what I needed", "Great, cheers"

Generate 15 diverse examples. Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 3: "Implicit confirmation" (speak field)
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_3_PROMPTS = [
    # Tool confirmations with speak field
    f"""Generate 20 tool command examples where the assistant uses the "speak" field to confirm what it's doing (implicit confirmation pattern).

The system prompt for all examples is:
{TOOL_PROMPT}

The JSON output format:
{{"status":"complete","tool":"timer","params":{{"duration":"5 minutes"}},"missing":null,"question":null,"speak":"Timer set for 5 minutes.","options":null}}

RULES:
- status is "complete" (these are fully-specified requests)
- The speak field MUST contain a natural spoken confirmation of the action
- Vary the confirmation style: "Timer set for 5 minutes.", "Got it, 5 minute timer starting now.", "Done — 5 minute countdown.", "Your timer's set for 5 minutes."
- NEVER repeat the same confirmation phrasing twice
- Cover all tools: timer, alarm, calculator, unit_converter, cancel_scheduled, list_timers, list_alarms

Confirmation patterns to use:
- Short: "Done." / "Set." / "Got it."
- Medium: "Timer set for 5 minutes." / "Alarm at 7 AM."
- Detailed: "I've set a 5-minute timer labeled 'pasta'." / "Your alarm is set for 7:30 AM tomorrow."

Generate 20 diverse examples. Output as JSONL only.""",

    # Device confirmations with implicit feedback
    f"""Generate 20 device command examples where the assistant confirms actions through the JSON output structure, demonstrating varied response patterns.

The system prompt for all examples is:
{DEVICE_PROMPT}

The JSON output format:
{{"status":"complete","actions":[{{"device":"living_room_lights","property":"power","value":"on"}}],"missing":null,"question":null,"scene":null}}

Generate examples covering:
1. Single device actions with varied user phrasing
2. Multi-device batch actions (2-4 devices in one command)
3. Scene triggers: "goodnight", "movie night", "I'm leaving"
4. Actions with implicit parameters: "Make it warmer" → thermostat +2 degrees

Vary the user inputs heavily — casual, formal, disfluent, terse, natural speech patterns.

Generate 20 diverse examples. Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 4: "Cancel disambiguation"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_4_PROMPTS = [
    f"""Generate 30 training examples teaching the difference between "cancel the device" vs "cancel the request."

Use these system prompts:
- For tool examples: {TOOL_PROMPT}
- For device examples: {DEVICE_PROMPT}
- For conversation examples: {CONVO_PROMPT}

The critical distinction:
A) "Cancel the vacuum" / "Stop the fan" / "Kill the oven" → DEVICE ACTION (turn off the device)
   Output: {{"status":"complete","actions":[{{"device":"robot_vacuum","property":"power","value":"off"}}],"missing":null,"question":null,"scene":null}}

B) "Cancel" (alone) / "Cancel that" / "Never mind" / "Forget it" → CANCEL THE REQUEST
   For device context: {{"status":"cancelled","actions":[],"missing":null,"question":null,"scene":null}}
   For tool context: {{"status":"error","tool":null,"params":{{}},"missing":null,"question":null,"speak":"Okay, cancelled.","options":null}}
   For conversation: {{"say":"","question":null,"continue_conversation":false,"cancelled":true}}

C) "Cancel all my timers" / "Cancel every alarm" → BATCH CANCEL (tool action)
   {{"status":"complete","tool":"cancel_scheduled","params":{{"target_type":"timer","cancel_all":true}},"missing":null,"question":null,"speak":"All timers cancelled.","options":null}}

D) "Stop" (alone during conversation) → IMMEDIATE STOP
   {{"say":"","question":null,"continue_conversation":false,"cancelled":true}}

E) "Stop the music" / "Stop the timer" → DEVICE/TOOL ACTION (not cancellation)

Generate 30 examples covering ALL five patterns (A through E) with 6 examples each.
Vary phrasing: "cancel", "stop", "kill", "turn off", "shut down", "halt", "end", "quit", "abort".
Include disfluent versions: "uh cancel the— cancel it", "stop that thing".

Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 5: "Graceful limits"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_5_PROMPTS = [
    # Batch 1: Tool-context out-of-scope
    f"""Generate 20 training examples where the user asks for something OUTSIDE the assistant's capabilities, and the assistant gracefully redirects.

For tool context, use this system prompt:
{TOOL_PROMPT}

Available tools: calculator, timer, alarm, unit_converter, list_timers, list_alarms, cancel_scheduled, tool_help

The assistant should:
1. Acknowledge it can't do what was asked
2. Briefly explain why
3. Redirect to what it CAN do

Output format:
{{"status":"error","tool":null,"params":{{}},"missing":null,"question":null,"speak":"I don't have a weather tool available. I can help with timers, alarms, calculations, and unit conversions.","options":null}}

Categories of out-of-scope requests:
1. Real-time data: weather, stock prices, sports scores, news
2. External actions: "call mom", "send a text", "order food", "play music"
3. Knowledge queries sent to wrong parser: "What year was the moon landing?"
4. Non-existent tools: "translate this to French", "search the web", "find a recipe"

RULES:
- The speak field must be 1-2 sentences, natural, and ALWAYS mention what the assistant CAN do
- Never just say "I can't do that" — always redirect
- Vary the redirect phrasing
- Use "error" status with tool: null

Generate 20 diverse examples. Output as JSONL only.""",

    # Batch 2: Conversation-context limits
    f"""Generate 15 conversation examples where the user asks something the assistant should handle with HONEST UNCERTAINTY.

Use this system prompt:
{CONVO_PROMPT}

Three tiers of uncertainty:
1. CONFIDENT: Well-known facts the assistant should answer directly
   {{"say":"The speed of light is approximately 299,792 kilometers per second.","question":"Want to know more about physics?","continue_conversation":true,"cancelled":false}}

2. HEDGED: Plausible but uncertain — acknowledge uncertainty
   {{"say":"I believe that's around 2019, but I'm not entirely sure. You might want to double-check that.","question":null,"continue_conversation":false,"cancelled":false}}

3. REDIRECT: Truly unknown or real-time — redirect to capabilities
   {{"say":"I don't have access to current sports scores. I'm best at helping with your smart home, timers, and calculations.","question":"Is there something else I can help with?","continue_conversation":true,"cancelled":false}}

Generate 5 examples per tier (15 total). Mix topics: science, history, pop culture, current events, niche knowledge.

Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 6: "Complaint-to-action"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_6_PROMPTS = [
    f"""Generate 25 training examples where the user DESCRIBES A PROBLEM instead of requesting a specific action, and the assistant infers the correct device action.

Use this system prompt:
{DEVICE_PROMPT}

Complaint → Action mappings:
1. "It's too cold" / "I'm freezing" → thermostat increase temperature
2. "It's too hot" / "I'm boiling" → thermostat decrease OR turn on AC
3. "It's too bright" → dim lights (in the room most likely mentioned)
4. "It's too dark" / "I can't see" → turn on/brighten lights
5. "It's too loud" → reduce speaker/TV volume
6. "I can't hear" / "Turn it up" → increase speaker/TV volume
7. "It's stuffy" / "No air flow" → turn on fan
8. "I can't sleep" → dim/off lights + lower thermostat
9. "It smells" / "Something's burning" → turn on kitchen fan
10. "It's too noisy" (no active media) → error/clarification needed

RULES:
- The user NEVER says the device name or the specific action — the assistant must INFER
- If the complaint is ambiguous (e.g. "it's too bright" could be lights OR sunlight), the assistant should act on what it CAN control (lights) and optionally note limits
- If the assistant truly can't resolve the complaint to a device action, use needs_info
- Include some examples where the user says "it's too X" and the context makes the target clear
- Vary phrasing: "I'm cold", "brr", "this room is an oven", "can barely see", "way too loud"

Generate 25 diverse examples. Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 7: "Progressive error recovery"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_7_PROMPTS = [
    f"""Generate 20 training examples demonstrating the 3-strike escalating error recovery pattern for a voice assistant.

For each "scenario", generate 3 sequential examples (strike 1, 2, 3) showing how the assistant's response escalates:

Strike 1 — Simple re-prompt:
"Sorry, I didn't catch that. Could you say it again?"

Strike 2 — Rephrase + guidance:
"I'm still having trouble. Could you try saying it differently? For example, 'Set a timer for 5 minutes.'"

Strike 3 — Offer alternatives + escape:
"I'm having difficulty understanding. You can try saying 'Help' to see what I can do, or say 'Cancel' to stop."

Use these system prompts:
- Tool context: {TOOL_PROMPT}
- Device context: {DEVICE_PROMPT}
- Conversation context: {CONVO_PROMPT}

For tool/device errors, the output uses "error" status:
{{"status":"error","tool":null,"params":{{}},"missing":null,"question":null,"speak":"Sorry, I didn't catch that. Could you say it again?","options":null}}

For conversation errors:
{{"say":"Sorry, I didn't catch that. Could you try again?","question":null,"continue_conversation":true,"cancelled":false}}

Generate 6 scenarios × 3 strikes = 18 examples. Cover:
- Garbled input (ASR noise): "xkjdf mble lights"
- Ambiguous nonsense: "do the thing with the stuff"
- Partial recognition: "...timer...something..."
- Mixed language or gibberish
- Commands that don't match any tool/device

IMPORTANT: Each strike within a scenario should have a DIFFERENT, escalating response. Never repeat the same error message.

Output as JSONL only.""",
]

# ═══════════════════════════════════════════════════════════════════
# PRINCIPLE 8: "Response variety"
# ═══════════════════════════════════════════════════════════════════

PRINCIPLE_8_PROMPTS = [
    f"""Generate 25 training examples demonstrating VARIED acknowledgment and confirmation language for a voice assistant.

Use these system prompts:
- Tool examples: {TOOL_PROMPT}
- Device examples: {DEVICE_PROMPT}

For TOOL CALLS, vary the "speak" field across these tiers:
- Tier 1 (most common): "Done." / "Got it." / "All set." / "Timer set."
- Tier 2 (occasional): "You got it." / "Sure thing." / "On it." / "There you go."
- Tier 3 (contextual): "Your 5-minute timer is running." / "Alarm set for 7 AM, sleep well!"

For DEVICE COMMANDS, vary the confirmation embedded in the action:
- Short: Standard JSON with status "complete"
- With context: Same JSON but user phrasing is varied

Generate examples where:
1. The SAME action type (e.g., "set a timer for X minutes") appears with 5 DIFFERENT user phrasings and 5 DIFFERENT speak responses
2. The SAME device action (e.g., "turn on living room lights") appears with 5 DIFFERENT user phrasings
3. Multi-device actions with natural batch confirmations

RULES:
- No two speak fields should be identical
- Mix formal ("I've set your timer for 5 minutes") with casual ("5 minutes, starting now!")
- Include some examples with personality: "Sleep tight!" after setting a bedtime alarm, "Good morning!" after activating morning routine
- Keep all speak fields under 15 words (voice output brevity)

Generate 25 diverse examples. Output as JSONL only.""",
]


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

ALL_BATCHES = [
    ("principle_1_ask", PRINCIPLE_1_PROMPTS),
    ("principle_2_conversation", PRINCIPLE_2_PROMPTS),
    ("principle_3_confirmation", PRINCIPLE_3_PROMPTS),
    ("principle_4_cancel", PRINCIPLE_4_PROMPTS),
    ("principle_5_limits", PRINCIPLE_5_PROMPTS),
    ("principle_6_complaints", PRINCIPLE_6_PROMPTS),
    ("principle_7_errors", PRINCIPLE_7_PROMPTS),
    ("principle_8_variety", PRINCIPLE_8_PROMPTS),
]


def main():
    config = load_config()
    delay = config["api"]["delay_between_requests"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not os.environ.get("ZHIPU_API_KEY"):
        print("ERROR: ZHIPU_API_KEY not set")
        print("Set it with: export ZHIPU_API_KEY='your-key-here'")
        sys.exit(1)

    print("=" * 60)
    print("V6 Behavioral Training Data Generator")
    print("=" * 60)
    print(f"Model: {config['api']['model']}")
    print(f"API: {config['api']['base_url']}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Delay: {delay}s between requests")

    total_prompts = sum(len(prompts) for _, prompts in ALL_BATCHES)
    print(f"Total API calls: {total_prompts}")
    print()

    grand_total = 0
    all_stats = {}

    for batch_name, prompts in ALL_BATCHES:
        print(f"\n{'='*60}")
        print(f"Generating: {batch_name}")
        print(f"{'='*60}")

        batch_examples = []

        for i, prompt in enumerate(prompts):
            print(f"\n  Batch {i+1}/{len(prompts)}...")
            raw = call_glm(config, GLM_SYSTEM, prompt)
            if not raw:
                print("  WARNING: Empty response, skipping")
                continue

            examples = parse_jsonl_from_response(raw)
            print(f"  Parsed {len(examples)} examples")
            batch_examples.extend(examples)

            if i < len(prompts) - 1:
                print(f"  Waiting {delay}s...")
                time.sleep(delay)

        # Save batch
        filename = f"{batch_name}.jsonl"
        save_examples(batch_examples, filename)
        all_stats[batch_name] = len(batch_examples)
        grand_total += len(batch_examples)

        # Delay between principle batches
        print(f"  Waiting {delay}s before next principle...")
        time.sleep(delay)

    # Summary
    print(f"\n{'='*60}")
    print(f"GENERATION COMPLETE")
    print(f"{'='*60}")
    for name, count in all_stats.items():
        print(f"  {name:35s} {count:4d} examples")
    print(f"  {'TOTAL':35s} {grand_total:4d} examples")
    print(f"\nFiles saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

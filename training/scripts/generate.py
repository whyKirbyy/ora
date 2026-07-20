#!/usr/bin/env python3
"""Generate synthetic training data using GLM-4.7 (Z.ai) API.

Reads seed examples, sends them to GLM-4.7 to generate diverse variations,
and saves each batch as a persistent JSONL file for verification.

Usage:
    python scripts/generate.py --category tool_calls --count 1
    python scripts/generate.py --category device_commands --count 3 --batch-size 30
    python scripts/generate.py --category conversation --count 2
    python scripts/generate.py --category edge_cases --count 1

Environment:
    ZHIPU_API_KEY: Your Z.ai API key (required)
"""

import argparse
import json
import os
import sys
import time
import glob
from datetime import datetime
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: 'requests' package not found. Install with: pip install requests")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("ERROR: 'pyyaml' package not found. Install with: pip install pyyaml")
    sys.exit(1)


# Paths
SCRIPT_DIR = Path(__file__).parent
TRAINING_DIR = SCRIPT_DIR.parent
CONFIG_PATH = TRAINING_DIR / "config.yaml"


def load_config():
    """Load config.yaml."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def load_seeds(category: str) -> list:
    """Load seed examples for a category."""
    seed_file = TRAINING_DIR / "seeds" / f"{category}.jsonl"
    if not seed_file.exists():
        print(f"ERROR: Seed file not found: {seed_file}")
        sys.exit(1)
    
    seeds = []
    with open(seed_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                seeds.append(json.loads(line))
    
    print(f"Loaded {len(seeds)} seed examples from {seed_file.name}")
    return seeds


def load_ora_prompt(config: dict, prompt_type: str) -> str:
    """Load an Ora backend prompt file."""
    key = f"ora_{prompt_type}"
    rel_path = config["paths"].get(key, "")
    if not rel_path:
        return ""
    
    prompt_path = TRAINING_DIR / rel_path
    if not prompt_path.exists():
        print(f"WARNING: Ora prompt not found: {prompt_path}")
        return ""
    
    with open(prompt_path, "r") as f:
        return f.read()


def get_next_batch_number() -> int:
    """Get the next batch number by scanning generated/ directory."""
    generated_dir = TRAINING_DIR / "generated"
    existing = glob.glob(str(generated_dir / "batch_*.jsonl"))
    if not existing:
        return 1
    
    numbers = []
    for path in existing:
        name = Path(path).stem  # e.g., "batch_001"
        try:
            num = int(name.split("_")[1])
            numbers.append(num)
        except (IndexError, ValueError):
            continue
    
    return max(numbers) + 1 if numbers else 1


def format_seeds_for_prompt(seeds: list, count: int = 5) -> str:
    """Format seed examples as a readable block for the generation prompt."""
    # Take a sample of seeds
    sample = seeds[:count]
    lines = []
    for seed in sample:
        user_input = seed["user_input"]
        expected = json.dumps(seed["expected_output"], ensure_ascii=False)
        lines.append(f'User: "{user_input}"\nOutput: {expected}')
    return "\n\n".join(lines)


def load_existing_inputs(category: str = None) -> list:
    """Load user_inputs from already-verified batches to avoid repeating them.

    Args:
        category: If provided, only load inputs from this category.
                  If None, load all inputs.

    Returns:
        List of user_input strings (lowercased).
    """
    verified_dir = TRAINING_DIR / "verified"
    if not verified_dir.exists():
        return []

    inputs = []
    for path in sorted(verified_dir.glob("batch_*.jsonl")):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if category and obj.get("category") != category:
                        continue
                    user = obj.get("user_input", "").strip()
                    if user:
                        inputs.append(user.lower())
                except (json.JSONDecodeError, KeyError):
                    continue
    return inputs


def format_avoidance_block(existing_inputs: list, max_show: int = 80) -> str:
    """Format a block of existing inputs to show what NOT to repeat.

    Samples a representative subset to fit in prompt context.
    """
    if not existing_inputs:
        return ""

    # Deduplicate
    unique = list(set(existing_inputs))

    # If too many, take a random sample (seeded for reproducibility)
    import random
    rng = random.Random(42)
    if len(unique) > max_show:
        sample = rng.sample(unique, max_show)
    else:
        sample = unique

    sample.sort()
    lines = [f'- "{inp}"' for inp in sample]
    return "\n".join(lines)


def build_generation_prompt(category: str, seeds: list, batch_size: int,
                           config: dict, existing_inputs: list = None) -> dict:
    """Build the system + user prompt for GLM-4.7 to generate training examples.
    
    Args:
        category: Example category to generate.
        seeds: Seed examples to show in the prompt.
        batch_size: Number of examples to request per batch.
        config: Loaded config dict.
        existing_inputs: Already-generated user_inputs to avoid repeating.
    
    Returns a dict with 'system' and 'user' keys.
    """
    # Show ALL seeds — we have few enough that token cost is minimal,
    # and every seed teaches GLM the correct format.
    seed_block = format_seeds_for_prompt(seeds, count=len(seeds))
    
    # Build avoidance block if we have existing inputs
    avoidance_block = ""
    if existing_inputs:
        avoid_text = format_avoidance_block(existing_inputs)
        avoidance_block = (
            f"\n\n=== EXISTING INPUTS — DO NOT REPEAT OR CLOSELY PARAPHRASE ===\n"
            f"We already have {len(existing_inputs)} examples. Do NOT generate "
            f"inputs that are similar to these (even with different numbers or "
            f"minor rewording). Here is a sample:\n"
            f"{avoid_text}\n"
            f"=== END EXISTING INPUTS ===\n"
        )
    
    if category == "tool_calls":
        # Load the actual tool_system.txt prompt for context
        tool_prompt = load_ora_prompt(config, "tool_system")
        
        system = (
            "You are a training data generator. Your job is to produce diverse, "
            "realistic user inputs and their correct JSON outputs for a voice assistant's "
            "tool-calling system.\n\n"
            "Output format: One JSON object per line (JSONL). Each line must be a valid JSON "
            'object with exactly two keys: "user_input" (what the user says) and '
            '"expected_output" (the correct JSON response).\n\n'

            "=== VALID TOOL NAMES (use ONLY these — no other tool names exist) ===\n"
            "calculator, timer, alarm, unit_converter, list_timers, list_alarms, "
            "cancel_scheduled, tool_help\n\n"

            "=== REQUIRED PARAMS PER TOOL (when status is \"complete\") ===\n"
            "- calculator: {\"expression\": \"<math expression as string>\"}\n"
            "- timer: {\"duration\": \"<natural language, e.g. '5 minutes'>\"} "
            "optional: \"label\"\n"
            "- alarm: {\"time\": \"<24h format, e.g. '07:30', '21:00', "
            "'tomorrow at 06:00'>\"} optional: \"label\"\n"
            "- unit_converter: {\"value\": <number>, \"from_unit\": \"<unit>\", "
            "\"to_unit\": \"<unit>\"}\n"
            "- list_timers: {} (no required params)\n"
            "- list_alarms: {} (no required params)\n"
            "- cancel_scheduled: {\"target_type\": \"timer\" or \"alarm\"} "
            "optional: \"label\" (to cancel specific one), \"cancel_all\" (boolean)\n"
            "  IMPORTANT: cancel_scheduled ALWAYS requires \"target_type\". "
            "Do NOT use \"type\", \"id\", \"scope\", or any other param name.\n"
            "- tool_help: {} optional: \"specific_tool\" (name of tool to get help for)\n\n"

            "=== STATUS RULES ===\n"
            "- \"complete\": all required params present, ready to execute\n"
            "- \"needs_info\": missing required param. MUST set \"missing\" (param name) "
            "and \"question\" (ask the user)\n"
            "- \"needs_confirmation\": ambiguous input. MUST set \"question\" and \"options\" "
            "(array of choices). Options for alarm times MUST use 24h format: "
            "[\"03:00\", \"15:00\"], NOT [\"3 AM\", \"3 PM\"]\n"
            "- \"error\": unsupported request or invalid tool. Set \"tool\" to null and "
            "\"speak\" MUST contain a helpful message (e.g., \"I don't have a weather tool "
            "available. I can help with calculations, timers, alarms, and unit conversions.\"). "
            "NEVER leave \"speak\" as null when status is \"error\".\n\n"

            "=== FORMAT RULES ===\n"
            "- Alarm times: ALWAYS use 24h format (\"07:30\", \"21:00\", \"03:00\", \"15:00\")\n"
            "- Timer durations: natural language (\"5 minutes\", \"an hour\", \"30 seconds\")\n"
            "- Calculator expressions: standard math notation as a string\n"
            "- Vary phrasing — polite, casual, abbreviated, verbose, commanding\n"
            "- Output ONLY the JSONL lines, nothing else. No markdown, no explanations."
        )
        
        user = (
            f"Here are examples of correct tool-call training data:\n\n"
            f"{seed_block}\n\n"
            f"{avoidance_block}"
            f"Generate {batch_size} NEW diverse examples following the EXACT same format. "
            "Include a mix of:\n"
            "- Calculator (various math expressions, percentages, scientific)\n"
            "- Timer (various durations, with/without labels)\n"
            "- Alarm (various times, AM/PM ambiguity, natural language dates)\n"
            "- Unit converter (length, weight, temperature, volume)\n"
            "- List timers/alarms queries\n"
            "- Cancel timer/alarm requests (MUST include target_type param)\n"
            "- Tool help requests (with and without specific_tool)\n"
            "- needs_info cases (missing required params — include question)\n"
            "- needs_confirmation cases (ambiguous times — include options in 24h format)\n"
            "- error cases (unsupported requests — MUST include speak message)\n\n"
            "=== DIVERSITY RULES (CRITICAL) ===\n"
            "1. NEVER start two inputs with the same two words (e.g., don't repeat "
            "'Set the', 'Turn on', 'What is')\n"
            "2. Use varied sentence structures: questions, commands, polite requests, "
            "fragments, run-on sentences, misspellings, slang, indirect requests\n"
            "3. Vary context: mention why they need it ('I'm baking a cake, how much "
            "is 3 cups in ml?'), time pressure ('quick, how much is...'), casual "
            "('yo what's 50 kg in pounds')\n"
            "4. Include natural speech patterns: filler words, corrections mid-sentence, "
            "abbreviations, contractions\n"
            "5. Don't just change numbers in the same template — change the entire "
            "sentence structure\n"
            "Each line must be a valid JSON object. Output ONLY the JSONL lines."
        )
    
    elif category == "device_commands":
        system = (
            "You are a training data generator. Your job is to produce diverse, "
            "realistic user inputs and their correct JSON outputs for a smart home "
            "voice assistant's device control system.\n\n"
            "Available devices and their properties:\n"
            "- LIGHTS (living_room_lights, bedroom_lights, kitchen_lights, bathroom_lights, "
            "hallway_lights): power (on/off), brightness (0-100), color (any color name — "
            "only living_room_lights and bedroom_lights support color)\n"
            "- FANS (living_room_fan, bedroom_fan, kitchen_fan): power (on/off), speed (1-5)\n"
            "- CLIMATE (thermostat, living_room_ac, bedroom_ac): power (on/off), "
            "temperature (16-30), mode (heat/cool/auto/off/fan)\n"
            "- ENTERTAINMENT (tv, speakers): power (on/off), volume (0-100), "
            "input (hdmi1/hdmi2/tv/usb — TV only)\n"
            "- SECURITY (front_door_lock, garage_door): state (lock/unlock for lock, "
            "open/close for garage door)\n"
            "- APPLIANCES (fridge, oven, coffee_maker): power (on/off), "
            "temperature (fridge 1-7, oven 50-250)\n\n"
            "Output format: JSONL. Each line has \"user_input\" and \"expected_output\".\n"
            "The expected_output must have: status (complete/needs_info/cancelled/error), "
            "actions (array of {device, property, value}), and optionally missing + question.\n\n"
            "CRITICAL RULES:\n"
            "- Use ONLY device IDs from the list above (or \"all_lights\" for all lights)\n"
            "- Use ONLY valid properties for each device type\n"
            '- Action words (on/off/lock/unlock/open/close) ARE values — status is "complete"\n'
            "- If a numeric value is missing, value is null and status is \"needs_info\"\n"
            "- Multi-device commands: include ALL actions, even those with null values\n"
            "- \"missing\" format: \"actions[N].value\" where N is the index\n"
            "- When status is \"needs_info\", MUST include \"question\" asking the user\n"
            "- Output ONLY the JSONL lines, nothing else."
        )
        
        user = (
            f"Here are examples of correct device command training data:\n\n"
            f"{seed_block}\n\n"
            f"{avoidance_block}"
            f"Generate {batch_size} NEW diverse examples. Include a mix of:\n"
            "- Single device commands (power, brightness, temperature, etc.)\n"
            "- Multi-device commands (2-4 devices at once)\n"
            "- Commands with all values provided (status: complete)\n"
            "- Commands missing numeric values (status: needs_info)\n"
            "- Pronoun resolution ('turn it on', 'set its speed')\n"
            "- Property inference ('dim the lights' = brightness, 'level 3' on fan = speed)\n"
            "- Cancelled requests\n\n"
            "=== DIVERSITY RULES (CRITICAL) ===\n"
            "1. NEVER start two inputs with the same two words\n"
            "2. Use varied sentence structures: 'Could you make the bedroom warmer?', "
            "'I want the hallway lights at half brightness', 'The garage needs to be shut', "
            "'Yo lock up the house', 'It's freezing, crank up the heat'\n"
            "3. Include indirect/contextual requests: 'it's too dark in here' (=lights), "
            "'I'm going to bed' (=lock doors, turn off lights), 'movie night setup' "
            "(=TV on, lights dim)\n"
            "4. Use colloquial language: 'blast the AC', 'kill the lights', 'crank it up', "
            "'shut everything down'\n"
            "5. Include typos and speech-to-text artifacts: 'tern on the lite', "
            "'set temperachure'\n"
            "6. Use ALL device types (not just lights and thermostat) — include oven, "
            "coffee maker, fridge, speakers, garage door, fans\n"
            "Each line must be a valid JSON object. Output ONLY the JSONL lines."
        )
    
    elif category == "conversation":
        system = (
            "You are a training data generator. Your job is to produce diverse, "
            "realistic conversation examples for a voice assistant named Ora.\n\n"
            "Output format: JSONL. Each line has \"user_input\" and \"expected_output\".\n"
            "The expected_output must have: say (string), question (string or null), "
            "continue_conversation (boolean), cancelled (boolean).\n\n"

            "=== IMPORTANT: WHAT IS AND IS NOT CONVERSATION ===\n"
            "Conversation mode is ONLY for general knowledge, small talk, chitchat, "
            "opinions, and explanations.\n"
            "The following topics are NOT conversation — they route to other systems:\n"
            "- Math calculations (\"What's 5+3?\", \"square root of 64\") -> calculator tool\n"
            "- Timer/alarm requests (\"Set a timer\", \"Wake me up\") -> timer/alarm tools\n"
            "- Unit conversions (\"Convert km to miles\") -> unit_converter tool\n"
            "- Device control (\"Turn on the lights\") -> device command system\n"
            "DO NOT generate examples where the user asks for math, timers, alarms, "
            "conversions, or device control. Those belong to other categories.\n\n"

            "=== CONVERSATION RULES ===\n"
            "- continue_conversation=true: when Ora asks a follow-up question\n"
            "- continue_conversation=false, cancelled=false: natural ending (goodbye, thanks)\n"
            "- continue_conversation=false, cancelled=true: user wants to stop immediately\n"
            "- \"say\" should be concise (this is voice output, not text — keep under 2 sentences)\n"
            "- \"question\" is a SEPARATE follow-up question field (string or null). "
            "Do NOT embed the question inside \"say\" — put it in the \"question\" field\n"
            "- Ora is knowledgeable, friendly, concise\n"
            "- Ora does NOT have real-time data (weather, news, stock prices)\n"
            "- Output ONLY the JSONL lines, nothing else."
        )
        
        user = (
            f"Here are examples of correct conversation training data:\n\n"
            f"{seed_block}\n\n"
            f"{avoidance_block}"
            f"Generate {batch_size} NEW diverse examples. Include a mix of:\n"
            "- Greetings and small talk\n"
            "- Factual questions (science, history, geography, language, culture)\n"
            "- Requests for explanations (how does X work)\n"
            "- Opinions and recommendations (books, movies, food)\n"
            "- Cancellations and interruptions (stop, never mind, I'm good)\n"
            "- Natural endings (thanks, bye, got it)\n"
            "- Topic switches ('never mind, tell me about X')\n"
            "- Follow-up conversations (where continue_conversation=true)\n\n"
            "=== DIVERSITY RULES (CRITICAL) ===\n"
            "1. NEVER start two inputs with the same two words\n"
            "2. Cover DIFFERENT topics — space, animals, cooking, sports, art, music, "
            "philosophy, technology, health, travel, weather patterns, languages, "
            "mythology, inventions\n"
            "3. Vary tone: curious child, bored teenager, excited learner, curt dismissal, "
            "grateful thanks, confused user\n"
            "4. Don't repeat the same cancellation phrasing — use 'nah forget it', "
            "'skip that', 'eh whatever', 'moving on', 'not interested anymore', "
            "'that's enough'\n"
            "5. Include multi-part questions, corrections ('wait actually I meant...'), "
            "and opinions ('I disagree, I think...')\n\n"
            "REMEMBER: Do NOT include math calculations, timer/alarm requests, "
            "unit conversions, or device commands. Those are separate categories.\n"
            "Keep answers voice-friendly — concise, natural, not too long. "
            "Each line must be a valid JSON object. Output ONLY the JSONL lines."
        )
    
    elif category == "edge_cases":
        system = (
            "You are a training data generator. Your job is to produce diverse edge case "
            "examples for a voice assistant. These test error handling, ambiguity resolution, "
            "and boundary conditions.\n\n"
            "Output format: JSONL. Each line has \"user_input\" and \"expected_output\".\n\n"

            "=== THE ASSISTANT HAS TWO SEPARATE OUTPUT SYSTEMS ===\n\n"

            "SYSTEM 1 — TOOL CALLS (for calculator, timer, alarm, unit_converter, "
            "list_timers, list_alarms, cancel_scheduled, tool_help):\n"
            "Format: {\"status\": \"...\", \"tool\": \"...\" or null, \"params\": {...}, "
            "\"missing\": ..., \"question\": ..., \"speak\": ..., \"options\": ...}\n"
            "- Tool names must be EXACTLY one of the 8 listed above, or null for errors\n"
            "- There is NO \"smart_home\", \"device_control\", \"weather\", \"music\", "
            "\"reminders\", or \"messaging\" tool. Those do not exist.\n"
            "- When status is \"error\", \"speak\" MUST contain a helpful message. "
            "NEVER leave speak as null on errors.\n"
            "- When status is \"needs_confirmation\", \"options\" MUST be an array. "
            "Alarm options use 24h format: [\"03:00\", \"15:00\"]\n"
            "- cancel_scheduled ALWAYS requires \"target_type\": \"timer\" or \"alarm\"\n\n"

            "SYSTEM 2 — DEVICE COMMANDS (for smart home devices):\n"
            "Format: {\"status\": \"...\", \"actions\": [{\"device\": \"...\", "
            "\"property\": \"...\", \"value\": ...}], \"missing\": ..., \"question\": ...}\n"
            "- Valid devices: living_room_lights, bedroom_lights, kitchen_lights, "
            "bathroom_lights, hallway_lights, living_room_fan, bedroom_fan, kitchen_fan, "
            "thermostat, living_room_ac, bedroom_ac, tv, speakers, front_door_lock, "
            "garage_door, fridge, oven, coffee_maker\n"
            "- Out-of-range values: set value to null, status to \"error\", and include "
            "\"question\" explaining the valid range\n"
            "- Ambiguous device: set device to null, status to \"needs_info\", include "
            "\"question\" asking which device\n\n"

            "=== EDGE CASE RULES ===\n"
            "- Every error MUST have either \"speak\" (tool errors) or \"question\" "
            "(device errors) explaining what went wrong\n"
            "- Mixed intent (device + tool in one sentence): use TOOL format with "
            "status \"error\" and speak explaining the limitation\n"
            "- Gibberish: use TOOL format with status \"error\" and speak asking to rephrase\n"
            "- Cancellation: use DEVICE format with status \"cancelled\" and empty actions\n"
            "- Output ONLY the JSONL lines, nothing else. No markdown, no explanations."
        )
        
        user = (
            f"Here are examples of correct edge case training data:\n\n"
            f"{seed_block}\n\n"
            f"{avoidance_block}"
            f"Generate {batch_size} NEW diverse edge cases.\n\n"
            "CRITICAL FORMAT: Each line MUST be a JSON object with EXACTLY two keys:\n"
            '  {"user_input": "<what the user says>", "expected_output": {<the response JSON>}}\n'
            "Do NOT output just the expected_output — you MUST wrap it.\n\n"
            "Include:\n"
            "- Requests for tools that don't exist (weather, music, reminders, messaging, "
            "navigation) — use TOOL format with status \"error\" and helpful speak message\n"
            "- Out-of-range device values (brightness 200, temperature -50, speed 10) — "
            "use DEVICE format with null value and question about valid range\n"
            "- Ambiguous device references ('the light', 'the fan') — use DEVICE format "
            "with needs_info and question listing options\n"
            "- Ambiguous alarm times (hours 1-5 without AM/PM) — use TOOL format with "
            "needs_confirmation and options in 24h format\n"
            "- Incomplete tool requests (missing required params)\n"
            "- Gibberish or unclear input\n"
            "- Mixed intent (device command + tool request in one sentence)\n"
            "- Cancellation in various phrasings\n\n"
            "=== DIVERSITY RULES (CRITICAL) ===\n"
            "1. NEVER start two inputs with the same two words\n"
            "2. Use creative edge cases: extremely long inputs, multiple conflicting "
            "requests, emotional outbursts, sarcasm, questions about Ora's capabilities\n"
            "3. Vary the error types — don't just repeat 'weather' requests\n"
            "4. Include realistic speech-to-text errors and ambiguities\n\n"
            "CRITICAL: Use ONLY the 8 valid tool names or null. "
            "There is no smart_home or device_control tool.\n"
            "Each line must be a valid JSON object with \"user_input\" and \"expected_output\". "
            "Output ONLY the JSONL lines."
        )
    
    else:
        print(f"ERROR: Unknown category: {category}")
        sys.exit(1)
    
    return {"system": system, "user": user}


def call_glm_api(config: dict, system_prompt: str, user_prompt: str) -> str:
    """Call the GLM-4.7 API and return the response text."""
    api_key = os.environ.get("ZHIPU_API_KEY")
    if not api_key:
        print("ERROR: ZHIPU_API_KEY environment variable not set.")
        print("Set it with: export ZHIPU_API_KEY='your-key-here'")
        sys.exit(1)
    
    base_url = config["api"]["base_url"]
    model = config["api"]["model"]
    url = f"{base_url}/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": config["generation"]["temperature"],
        "max_tokens": config["generation"]["max_tokens"],
        # Disable GLM-4.7 "thinking" mode — otherwise reasoning_tokens eat the
        # entire max_tokens budget and nothing is left for actual content output.
        "thinking": {"type": "disabled"},
    }
    
    print(f"  Calling {model} at {base_url}...")
    start = time.time()
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        print(f"  API HTTP error: {e}")
        print(f"  Response: {response.text[:500]}")
        return ""
    except requests.exceptions.RequestException as e:
        print(f"  API request error: {e}")
        return ""
    
    elapsed = time.time() - start
    
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    
    # Token usage
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    reasoning_tokens = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    content_tokens = completion_tokens - reasoning_tokens
    
    print(f"  Response received in {elapsed:.1f}s "
          f"({prompt_tokens} prompt + {content_tokens} content"
          f"{f' + {reasoning_tokens} reasoning' if reasoning_tokens else ''} tokens)")
    
    return content


def parse_response_to_examples(raw_response: str, category: str) -> list:
    """Parse the raw API response into individual training examples.
    
    The response should be JSONL (one JSON object per line).
    We handle common issues: markdown code blocks, extra whitespace, etc.
    """
    # Strip markdown code blocks if present
    text = raw_response.strip()
    if text.startswith("```"):
        # Remove opening ```json or ``` line
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    
    examples = []
    errors = []
    
    for i, line in enumerate(text.split("\n"), 1):
        line = line.strip()
        if not line:
            continue
        
        try:
            obj = json.loads(line)
            
            # Ensure it has the expected structure
            if "user_input" not in obj:
                errors.append(f"  Line {i}: missing 'user_input' key")
                continue
            if "expected_output" not in obj:
                errors.append(f"  Line {i}: missing 'expected_output' key")
                continue
            
            # Add category metadata
            obj["category"] = category
            obj["generated"] = True
            
            examples.append(obj)
        except json.JSONDecodeError as e:
            errors.append(f"  Line {i}: invalid JSON: {e}")
    
    if errors:
        print(f"  Parse warnings ({len(errors)} issues):")
        for err in errors[:5]:  # Show first 5
            print(err)
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")
    
    return examples


def save_batch(examples: list, batch_num: int) -> Path:
    """Save a batch of examples to generated/ directory."""
    generated_dir = TRAINING_DIR / "generated"
    generated_dir.mkdir(exist_ok=True)
    
    batch_file = generated_dir / f"batch_{batch_num:03d}.jsonl"
    
    with open(batch_file, "w") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    
    return batch_file


def save_log_entry(batch_num: int, category: str, batch_size: int,
                   examples_count: int, tokens_in: int, tokens_out: int,
                   elapsed: float):
    """Append to the generation log."""
    log_file = TRAINING_DIR / "generated" / "generation_log.jsonl"
    
    entry = {
        "timestamp": datetime.now().isoformat(),
        "batch_num": batch_num,
        "category": category,
        "requested_size": batch_size,
        "generated_count": examples_count,
        "elapsed_seconds": round(elapsed, 1),
    }
    
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate training data via GLM-4.7")
    parser.add_argument("--category", required=True,
                        choices=["tool_calls", "device_commands", "conversation", "edge_cases"],
                        help="Category of examples to generate")
    parser.add_argument("--count", type=int, default=1,
                        help="Number of batches to generate (default: 1)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Examples per batch (default: from config.yaml)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the prompt without calling the API")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config()
    batch_size = args.batch_size or config["generation"]["batch_size"]
    delay = config["api"]["delay_between_requests"]
    
    # Load seeds
    seeds = load_seeds(args.category)
    
    print(f"\n{'='*60}")
    print(f"Generating {args.count} batch(es) of {batch_size} {args.category} examples")
    print(f"Model: {config['api']['model']}")
    print(f"API: {config['api']['base_url']}")
    print(f"{'='*60}\n")
    
    # Load existing inputs to avoid repetition
    existing_inputs = load_existing_inputs(args.category)
    if existing_inputs:
        print(f"Loaded {len(existing_inputs)} existing {args.category} inputs to avoid")
    
    # Build prompt
    prompts = build_generation_prompt(
        args.category, seeds, batch_size, config,
        existing_inputs=existing_inputs,
    )
    
    if args.dry_run:
        print("=== SYSTEM PROMPT ===")
        print(prompts["system"][:500])
        print("...\n")
        print("=== USER PROMPT ===")
        print(prompts["user"][:500])
        print("...")
        print(f"\n(Dry run — would generate {args.count} batch(es) of {batch_size})")
        return
    
    # Check API key
    if not os.environ.get("ZHIPU_API_KEY"):
        print("ERROR: ZHIPU_API_KEY environment variable not set.")
        print("Set it with: export ZHIPU_API_KEY='your-key-here'")
        sys.exit(1)
    
    total_generated = 0
    batch_start_num = get_next_batch_number()
    
    for i in range(args.count):
        batch_num = batch_start_num + i
        print(f"\n--- Batch {batch_num} ({i+1}/{args.count}) ---")
        
        start = time.time()
        raw_response = call_glm_api(config, prompts["system"], prompts["user"])
        elapsed = time.time() - start
        
        if not raw_response:
            print(f"  FAILED — empty response, skipping")
            continue
        
        # Parse examples
        examples = parse_response_to_examples(raw_response, args.category)
        
        if not examples:
            print(f"  FAILED — no valid examples parsed")
            # Save raw response for debugging
            debug_file = TRAINING_DIR / "generated" / f"batch_{batch_num:03d}_raw_debug.txt"
            with open(debug_file, "w") as f:
                f.write(raw_response)
            print(f"  Raw response saved to {debug_file.name}")
            continue
        
        # Save batch
        batch_file = save_batch(examples, batch_num)
        save_log_entry(batch_num, args.category, batch_size, len(examples), 0, 0, elapsed)
        
        total_generated += len(examples)
        print(f"  Saved {len(examples)} examples to {batch_file.name}")
        
        # Rate limiting between batches
        if i < args.count - 1:
            print(f"  Waiting {delay}s before next batch...")
            time.sleep(delay)
    
    print(f"\n{'='*60}")
    print(f"Done! Generated {total_generated} examples across {args.count} batch(es)")
    print(f"Files saved in: {TRAINING_DIR / 'generated'}")
    print(f"\nNext step: python scripts/verify.py --batch batch_{batch_start_num:03d}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

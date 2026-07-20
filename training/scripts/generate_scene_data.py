#!/usr/bin/env python3
"""
Generate 200+ scene/routine training examples for Ora voice assistant.
No external API calls — all examples are hardcoded.

Categories:
  1. Direct Scene Triggers       (80 — 10 per scene)
  2. Scene + Additional Commands (30)
  3. Ambiguous / Unknown Scenes  (20)
  4. Hard Negatives — NOT a Scene(40)
  5. Disfluent Scene Triggers    (30)

Output: generated_v5/expanded_scenes.jsonl  (ShareGPT format)
"""

import json
import os
from pathlib import Path

SYSTEM_PROMPT = (
    'You are a smart home command parser. Output ONLY valid JSON. No explanations. No markdown.\n'
    '\n'
    '# ACTION WORD EXTRACTION\n'
    '\n'
    'These words ARE values - extract immediately, do NOT set null:\n'
    '- "turn ON/OFF", "switch ON/OFF" -> property: power, value: "on"/"off"\n'
    '- "LOCK/UNLOCK" -> property: state, value: "lock"/"unlock"\n'
    '- "OPEN/CLOSE" -> property: state, value: "open"/"close"\n'
    '- Numbers: "150 degrees" -> value: 150, "50%" -> value: 50, "speed 3" -> value: 3\n'
    '\n'
    'Set value: null ONLY when no action word AND no number is provided.\n'
    '\n'
    '# PROPERTY INFERENCE\n'
    '\n'
    '- FANS: "level X" or "speed X" -> property: "speed"\n'
    '- LIGHTS: "level X" or "X percent" -> property: "brightness"\n'
    '- THERMOSTATS/AC: "X degrees" -> property: "temperature"\n'
    '\n'
    '# JSON OUTPUT\n'
    '\n'
    '{"status": "complete|needs_info|needs_confirmation|cancelled|error", '
    '"actions": [{"device": "device_id", "property": "property_name", "value": "value_or_null"}], '
    '"missing": "actions[N].value or null", "question": "question or null", '
    '"scene": "scene_name or null"}\n'
    '\n'
    'Status rules:\n'
    '- "complete": ALL actions have values and no safety confirmation needed\n'
    '- "needs_info": At least one action has null value\n'
    '- "needs_confirmation": Security/safety-critical action requires user confirmation. '
    'Use for: unlock, garage open, oven temperature setting\n'
    '- "cancelled": User said "never mind", "cancel", "forget it" -> actions: []\n'
    '- "error": Cannot process\n'
    '\n'
    'Scene rules:\n'
    '- When user triggers a scene/routine (e.g. "goodnight", "movie night"), '
    'set scene to the scene name and actions to []\n'
    '- Available scenes: bedtime, morning, movie_night, away, dinner, party, focus, relax\n'
    '- For non-scene commands, set scene to null\n'
    '\n'
    '# CRITICAL RULE\n'
    '\n'
    'The actions array MUST contain EVERY action the user requested, including those with null values. '
    'Never omit actions.\n'
    '\n'
    '# FOLLOW-UP HANDLING\n'
    '\n'
    'When the input contains "THIS IS A FOLLOW-UP" context, it means the user is answering a '
    'clarifying question. Extract the new value from their reply and merge it with the previous '
    'actions. The context provides the previous state \u2014 update null values with the user\'s answer.\n'
    '\n'
    '# AVAILABLE DEVICES\n'
    '\n'
    'living_room_lights | power: on, off | brightness: 0-100 | color: any\n'
    'bedroom_lights | power: on, off | brightness: 0-100 | color: any\n'
    'kitchen_lights | power: on, off | brightness: 0-100\n'
    'bathroom_lights | power: on, off | brightness: 0-100\n'
    'hallway_lights | power: on, off | brightness: 0-100\n'
    'living_room_fan | power: on, off | speed: 1-5\n'
    'bedroom_fan | power: on, off | speed: 1-5\n'
    'kitchen_fan | power: on, off | speed: 1-5\n'
    'thermostat | temperature: 16-30 | mode: heat, cool, auto, off\n'
    'living_room_ac | power: on, off | temperature: 16-30 | mode: cool, heat, fan, auto\n'
    'bedroom_ac | power: on, off | temperature: 16-30 | mode: cool, heat, fan, auto\n'
    'tv | power: on, off | volume: 0-100 | input: hdmi1, hdmi2, tv, usb\n'
    'speakers | power: on, off | volume: 0-100\n'
    'front_door_lock | state: lock, unlock\n'
    'garage_door | state: open, close\n'
    'fridge | power: on, off | temperature: 1-7\n'
    'oven | power: on, off | temperature: 50-250\n'
    'coffee_maker | power: on, off\n'
    '\n'
    'Output ONLY the JSON object.'
)


def make_example(human: str, gpt_obj: dict) -> dict:
    """Build a single ShareGPT training example."""
    return {
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT},
            {"from": "human", "value": human},
            {"from": "gpt", "value": json.dumps(gpt_obj, separators=(",", ":"))},
        ]
    }


def scene_complete(scene: str) -> dict:
    return {"status": "complete", "actions": [], "missing": None, "question": None, "scene": scene}


# ---------------------------------------------------------------------------
# 1. DIRECT SCENE TRIGGERS  (80 total — 10 per scene)
# ---------------------------------------------------------------------------
DIRECT_SCENES: dict[str, list[str]] = {
    "bedtime": [
        "goodnight",
        "I'm going to bed",
        "bedtime",
        "time for sleep",
        "heading to bed",
        "lights out for the night",
        "night night",
        "going to sleep now",
        "ready for bed",
        "bed time please",
    ],
    "morning": [
        "good morning",
        "I'm up",
        "wake up mode",
        "morning routine",
        "start my day",
        "rise and shine",
        "wakey wakey",
        "time to get up",
        "morning time",
        "I just woke up",
    ],
    "movie_night": [
        "movie time",
        "let's watch a movie",
        "movie night setup",
        "I'm going to watch a movie",
        "cinema mode",
        "film time",
        "movie night please",
        "start movie night",
        "it's movie night",
        "set up for a movie",
    ],
    "away": [
        "I'm leaving",
        "goodbye house",
        "leaving home",
        "going out",
        "away mode",
        "nobody's home",
        "we're heading out",
        "I'm off",
        "leaving now",
        "everyone's gone",
    ],
    "dinner": [
        "dinner time",
        "time to eat",
        "setting up for dinner",
        "mealtime",
        "supper time",
        "dinner is ready",
        "it's time for dinner",
        "let's eat",
        "food time",
        "time for supper",
    ],
    "party": [
        "party mode",
        "we're having people over",
        "party time",
        "guests are coming",
        "let's get the party started",
        "start the party",
        "time to party",
        "people are coming over",
        "having a party tonight",
        "house party mode",
    ],
    "focus": [
        "focus mode",
        "I need to concentrate",
        "study time",
        "work mode",
        "do not disturb",
        "time to focus",
        "deep work mode",
        "concentration mode",
        "I need to study",
        "help me focus",
    ],
    "relax": [
        "relax mode",
        "time to unwind",
        "chill mode",
        "relaxation time",
        "wind down",
        "I want to relax",
        "zen mode",
        "time to chill",
        "let me relax",
        "unwinding for the evening",
    ],
}

direct_examples = []
for scene_name, phrases in DIRECT_SCENES.items():
    for phrase in phrases:
        direct_examples.append(make_example(phrase, scene_complete(scene_name)))


# ---------------------------------------------------------------------------
# 2. SCENE + ADDITIONAL COMMANDS  (30 examples)
# ---------------------------------------------------------------------------
scene_plus_actions = [
    # bedtime + overrides
    (
        "Goodnight, but leave the hallway lights on",
        {
            "status": "complete",
            "actions": [{"device": "hallway_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "bedtime",
        },
    ),
    (
        "Bedtime, and set the bedroom fan to speed 2",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_fan", "property": "speed", "value": 2}],
            "missing": None, "question": None, "scene": "bedtime",
        },
    ),
    (
        "Time for bed, but keep the bathroom light on at 10 percent",
        {
            "status": "complete",
            "actions": [{"device": "bathroom_lights", "property": "brightness", "value": 10}],
            "missing": None, "question": None, "scene": "bedtime",
        },
    ),
    (
        "Goodnight, and lock the front door",
        {
            "status": "needs_confirmation",
            "actions": [{"device": "front_door_lock", "property": "state", "value": "lock"}],
            "missing": None,
            "question": "Just to confirm — you'd like me to lock the front door as part of bedtime?",
            "scene": "bedtime",
        },
    ),
    # morning + extras
    (
        "Good morning, and start the coffee maker",
        {
            "status": "complete",
            "actions": [{"device": "coffee_maker", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "morning",
        },
    ),
    (
        "Morning routine, but set the thermostat to 22",
        {
            "status": "complete",
            "actions": [{"device": "thermostat", "property": "temperature", "value": 22}],
            "missing": None, "question": None, "scene": "morning",
        },
    ),
    (
        "I'm up, turn on the kitchen lights too",
        {
            "status": "complete",
            "actions": [{"device": "kitchen_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "morning",
        },
    ),
    (
        "Good morning and set bedroom AC to 24 degrees",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_ac", "property": "temperature", "value": 24}],
            "missing": None, "question": None, "scene": "morning",
        },
    ),
    # movie_night + extras
    (
        "Movie night, and set the AC to 22",
        {
            "status": "complete",
            "actions": [{"device": "living_room_ac", "property": "temperature", "value": 22}],
            "missing": None, "question": None, "scene": "movie_night",
        },
    ),
    (
        "Let's watch a movie, turn the speakers volume to 60",
        {
            "status": "complete",
            "actions": [{"device": "speakers", "property": "volume", "value": 60}],
            "missing": None, "question": None, "scene": "movie_night",
        },
    ),
    (
        "Movie night but keep the hallway light on",
        {
            "status": "complete",
            "actions": [{"device": "hallway_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "movie_night",
        },
    ),
    (
        "Cinema mode and switch TV input to HDMI 2",
        {
            "status": "complete",
            "actions": [{"device": "tv", "property": "input", "value": "hdmi2"}],
            "missing": None, "question": None, "scene": "movie_night",
        },
    ),
    # away + extras
    (
        "I'm leaving, and lock the front door",
        {
            "status": "needs_confirmation",
            "actions": [{"device": "front_door_lock", "property": "state", "value": "lock"}],
            "missing": None,
            "question": "Just to confirm — you'd like me to lock the front door?",
            "scene": "away",
        },
    ),
    (
        "Leaving home, close the garage door",
        {
            "status": "needs_confirmation",
            "actions": [{"device": "garage_door", "property": "state", "value": "close"}],
            "missing": None,
            "question": "Just to confirm — you want me to close the garage door?",
            "scene": "away",
        },
    ),
    (
        "Away mode, and set thermostat to 18",
        {
            "status": "complete",
            "actions": [{"device": "thermostat", "property": "temperature", "value": 18}],
            "missing": None, "question": None, "scene": "away",
        },
    ),
    (
        "Going out, turn off the oven",
        {
            "status": "complete",
            "actions": [{"device": "oven", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": "away",
        },
    ),
    # dinner + extras
    (
        "Dinner time, and set the living room lights to 70 percent",
        {
            "status": "complete",
            "actions": [{"device": "living_room_lights", "property": "brightness", "value": 70}],
            "missing": None, "question": None, "scene": "dinner",
        },
    ),
    (
        "Supper time, turn on the kitchen fan",
        {
            "status": "complete",
            "actions": [{"device": "kitchen_fan", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "dinner",
        },
    ),
    (
        "Mealtime but keep the TV on",
        {
            "status": "complete",
            "actions": [{"device": "tv", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": "dinner",
        },
    ),
    # party + extras
    (
        "Party mode, and set the speakers to 80",
        {
            "status": "complete",
            "actions": [{"device": "speakers", "property": "volume", "value": 80}],
            "missing": None, "question": None, "scene": "party",
        },
    ),
    (
        "Party time, set living room lights to blue",
        {
            "status": "complete",
            "actions": [{"device": "living_room_lights", "property": "color", "value": "blue"}],
            "missing": None, "question": None, "scene": "party",
        },
    ),
    (
        "Time to party, and turn on the living room fan to speed 3",
        {
            "status": "complete",
            "actions": [{"device": "living_room_fan", "property": "speed", "value": 3}],
            "missing": None, "question": None, "scene": "party",
        },
    ),
    # focus + extras
    (
        "Focus mode, and turn off the TV",
        {
            "status": "complete",
            "actions": [{"device": "tv", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": "focus",
        },
    ),
    (
        "Work mode, set bedroom lights to 100",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "brightness", "value": 100}],
            "missing": None, "question": None, "scene": "focus",
        },
    ),
    (
        "Study time, turn off the speakers",
        {
            "status": "complete",
            "actions": [{"device": "speakers", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": "focus",
        },
    ),
    (
        "Do not disturb, and set bedroom AC to cool at 21 degrees",
        {
            "status": "complete",
            "actions": [
                {"device": "bedroom_ac", "property": "temperature", "value": 21},
                {"device": "bedroom_ac", "property": "mode", "value": "cool"},
            ],
            "missing": None, "question": None, "scene": "focus",
        },
    ),
    # relax + extras
    (
        "Relax mode, set living room lights to warm",
        {
            "status": "complete",
            "actions": [{"device": "living_room_lights", "property": "color", "value": "warm"}],
            "missing": None, "question": None, "scene": "relax",
        },
    ),
    (
        "Chill mode, and set the living room fan to speed 1",
        {
            "status": "complete",
            "actions": [{"device": "living_room_fan", "property": "speed", "value": 1}],
            "missing": None, "question": None, "scene": "relax",
        },
    ),
    (
        "Time to unwind, put the TV on HDMI 1 and volume 30",
        {
            "status": "complete",
            "actions": [
                {"device": "tv", "property": "input", "value": "hdmi1"},
                {"device": "tv", "property": "volume", "value": 30},
            ],
            "missing": None, "question": None, "scene": "relax",
        },
    ),
    (
        "Wind down, and turn the bedroom lights to 20 percent",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "brightness", "value": 20}],
            "missing": None, "question": None, "scene": "relax",
        },
    ),
]

scene_action_examples = [make_example(h, g) for h, g in scene_plus_actions]


# ---------------------------------------------------------------------------
# 3. AMBIGUOUS / UNKNOWN SCENES  (20 examples)
# ---------------------------------------------------------------------------
ambiguous_scenes = [
    (
        "Activate romance mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a romance scene configured. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would one of those work, or would you like to control specific devices?",
            "scene": None,
        },
    ),
    (
        "Set up for yoga",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a yoga scene. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would you like me to use one of those, or adjust specific devices?",
            "scene": None,
        },
    ),
    (
        "Game night",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a game night scene. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would you like to use one of those instead?",
            "scene": None,
        },
    ),
    (
        "Reading mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a reading scene. Would you like me to activate the focus or relax scene, or would you prefer to set specific lights?",
            "scene": None,
        },
    ),
    (
        "Date night",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a date night scene configured. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would one of those work?",
            "scene": None,
        },
    ),
    (
        "Meditation mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a meditation scene. The closest options are focus or relax. Would you like me to activate one of those?",
            "scene": None,
        },
    ),
    (
        "Workout mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a workout scene configured. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would one of those work?",
            "scene": None,
        },
    ),
    (
        "Activate cooking mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a cooking scene. The closest option might be dinner. Would you like me to activate that, or adjust specific devices?",
            "scene": None,
        },
    ),
    (
        "Spa mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a spa scene configured. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would one of those work?",
            "scene": None,
        },
    ),
    (
        "Gaming session",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a gaming scene. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would you like to use one of those?",
            "scene": None,
        },
    ),
    (
        "Cleaning mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a cleaning scene configured. Would you like me to control specific devices, or use one of the available scenes: bedtime, morning, movie_night, away, dinner, party, focus, relax?",
            "scene": None,
        },
    ),
    (
        "Nap time",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a nap scene. Would you like me to activate bedtime or relax instead?",
            "scene": None,
        },
    ),
    (
        "Baby mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a baby scene configured. Available scenes are: bedtime, morning, movie_night, away, dinner, party, focus, and relax. Would you like to use one of those?",
            "scene": None,
        },
    ),
    (
        "Karaoke mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a karaoke scene. The closest might be party mode. Would you like me to activate that instead?",
            "scene": None,
        },
    ),
    (
        "Activate sunset mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a sunset scene configured. Would you like me to use the relax scene, or set specific lights to a warm color?",
            "scene": None,
        },
    ),
    (
        "Homework mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a homework scene. Would you like me to activate focus mode instead?",
            "scene": None,
        },
    ),
    (
        "Dance mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a dance scene. The closest might be party mode. Would you like me to use that?",
            "scene": None,
        },
    ),
    (
        "Set things up for the evening",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I have a few evening scenes available: dinner, movie_night, relax, or bedtime. Which one would you like?",
            "scene": None,
        },
    ),
    (
        "Make it nice in here",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I'd be happy to help! Would you like me to activate a scene like relax or dinner, or would you prefer to adjust specific devices?",
            "scene": None,
        },
    ),
    (
        "Cozy mode",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a cozy scene. The closest might be relax mode. Would you like me to activate that?",
            "scene": None,
        },
    ),
]

ambiguous_examples = [make_example(h, g) for h, g in ambiguous_scenes]


# ---------------------------------------------------------------------------
# 4. HARD NEGATIVES — NOT A SCENE  (40 examples)
# ---------------------------------------------------------------------------
hard_negatives = [
    # Mentions bedtime context but is a specific device command
    (
        "Turn off the bedroom lights, I'm going to bed",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Set the lights to movie mode",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like for the living room lights?",
            "scene": None,
        },
    ),
    (
        "I'm leaving the kitchen",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "Would you like me to turn off the kitchen lights or do something else?",
            "scene": None,
        },
    ),
    (
        "Turn everything off",
        {
            "status": "complete",
            "actions": [
                {"device": "living_room_lights", "property": "power", "value": "off"},
                {"device": "bedroom_lights", "property": "power", "value": "off"},
                {"device": "kitchen_lights", "property": "power", "value": "off"},
                {"device": "bathroom_lights", "property": "power", "value": "off"},
                {"device": "hallway_lights", "property": "power", "value": "off"},
                {"device": "living_room_fan", "property": "power", "value": "off"},
                {"device": "bedroom_fan", "property": "power", "value": "off"},
                {"device": "kitchen_fan", "property": "power", "value": "off"},
                {"device": "living_room_ac", "property": "power", "value": "off"},
                {"device": "bedroom_ac", "property": "power", "value": "off"},
                {"device": "tv", "property": "power", "value": "off"},
                {"device": "speakers", "property": "power", "value": "off"},
                {"device": "coffee_maker", "property": "power", "value": "off"},
            ],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Make it cozy",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "What would you like me to adjust? I can change the lighting, temperature, or activate a scene like relax.",
            "scene": None,
        },
    ),
    (
        "Turn off all the lights before bed",
        {
            "status": "complete",
            "actions": [
                {"device": "living_room_lights", "property": "power", "value": "off"},
                {"device": "bedroom_lights", "property": "power", "value": "off"},
                {"device": "kitchen_lights", "property": "power", "value": "off"},
                {"device": "bathroom_lights", "property": "power", "value": "off"},
                {"device": "hallway_lights", "property": "power", "value": "off"},
            ],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Dim the living room lights for the movie",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like for the living room lights?",
            "scene": None,
        },
    ),
    (
        "I want the bedroom lights off when I go to sleep",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Close the garage, we're going out",
        {
            "status": "needs_confirmation",
            "actions": [{"device": "garage_door", "property": "state", "value": "close"}],
            "missing": None,
            "question": "Just to confirm — you'd like me to close the garage door?",
            "scene": None,
        },
    ),
    (
        "Put the lights on for the morning",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_lights", "property": "power", "value": "on"}],
            "missing": None,
            "question": "I've turned on the living room lights. Would you like other lights on too?",
            "scene": None,
        },
    ),
    (
        "Turn the TV on, I want to watch something",
        {
            "status": "complete",
            "actions": [{"device": "tv", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Switch off the living room before I leave",
        {
            "status": "complete",
            "actions": [
                {"device": "living_room_lights", "property": "power", "value": "off"},
                {"device": "living_room_fan", "property": "power", "value": "off"},
                {"device": "living_room_ac", "property": "power", "value": "off"},
            ],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Make the bedroom darker",
        {
            "status": "needs_info",
            "actions": [{"device": "bedroom_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like for the bedroom lights?",
            "scene": None,
        },
    ),
    (
        "The party is over, turn the music off",
        {
            "status": "complete",
            "actions": [{"device": "speakers", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "I'm done studying, turn off the desk lamp",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I don't have a desk lamp in my device list. Would you like me to turn off the bedroom lights or another device?",
            "scene": None,
        },
    ),
    (
        "Turn on the lights, it's dinner time",
        {
            "status": "complete",
            "actions": [
                {"device": "kitchen_lights", "property": "power", "value": "on"},
                {"device": "living_room_lights", "property": "power", "value": "on"},
            ],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "I need some light to focus",
        {
            "status": "needs_info",
            "actions": [],
            "missing": None,
            "question": "Which lights would you like me to turn on?",
            "scene": None,
        },
    ),
    (
        "Lock the door, I'm going to bed now",
        {
            "status": "needs_confirmation",
            "actions": [{"device": "front_door_lock", "property": "state", "value": "lock"}],
            "missing": None,
            "question": "Just to confirm — you'd like me to lock the front door?",
            "scene": None,
        },
    ),
    (
        "Turn down the AC, it's too cold for sleeping",
        {
            "status": "needs_info",
            "actions": [{"device": "bedroom_ac", "property": "temperature", "value": None}],
            "missing": "actions[0].value",
            "question": "What temperature would you like for the bedroom AC?",
            "scene": None,
        },
    ),
    (
        "Lower the volume, we're about to eat",
        {
            "status": "needs_info",
            "actions": [{"device": "tv", "property": "volume", "value": None}],
            "missing": "actions[0].value",
            "question": "What volume level would you like?",
            "scene": None,
        },
    ),
    (
        "Set the bedroom lights to 50 for bedtime",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "brightness", "value": 50}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "I'm awake, turn on the bathroom light",
        {
            "status": "complete",
            "actions": [{"device": "bathroom_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "We need lights for the party, turn them all on",
        {
            "status": "complete",
            "actions": [
                {"device": "living_room_lights", "property": "power", "value": "on"},
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "kitchen_lights", "property": "power", "value": "on"},
                {"device": "bathroom_lights", "property": "power", "value": "on"},
                {"device": "hallway_lights", "property": "power", "value": "on"},
            ],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Turn the fan on, I can't focus",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_fan", "property": "power", "value": "on"}],
            "missing": None,
            "question": None,
            "scene": None,
        },
    ),
    (
        "Put the hallway light on, I'm going to the bedroom",
        {
            "status": "complete",
            "actions": [{"device": "hallway_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Set the living room to relax lighting",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like for the living room lights?",
            "scene": None,
        },
    ),
    (
        "Make the room brighter, I'm working",
        {
            "status": "needs_info",
            "actions": [{"device": "living_room_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like?",
            "scene": None,
        },
    ),
    (
        "Turn off the coffee maker, I'm leaving for work",
        {
            "status": "complete",
            "actions": [{"device": "coffee_maker", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "It's bedtime for the kids, dim the hallway to 15",
        {
            "status": "complete",
            "actions": [{"device": "hallway_lights", "property": "brightness", "value": 15}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Turn on some music for the dinner",
        {
            "status": "complete",
            "actions": [{"device": "speakers", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Switch the bedroom lights off, movie's starting",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "I'm about to leave, is the garage closed?",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "I can't check the current state of the garage door. Would you like me to close it?",
            "scene": None,
        },
    ),
    (
        "Turn on the kitchen light, I'm making dinner",
        {
            "status": "complete",
            "actions": [{"device": "kitchen_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Set the thermostat to 19 before we go out",
        {
            "status": "complete",
            "actions": [{"device": "thermostat", "property": "temperature", "value": 19}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "I'm home from the party, turn on the hallway lights",
        {
            "status": "complete",
            "actions": [{"device": "hallway_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Switch off the TV, the movie's over",
        {
            "status": "complete",
            "actions": [{"device": "tv", "property": "power", "value": "off"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "Get the house ready for tonight",
        {
            "status": "needs_info", "actions": [], "missing": None,
            "question": "What are your plans for tonight? I can set up movie_night, dinner, party, or relax scenes, or adjust specific devices.",
            "scene": None,
        },
    ),
    (
        "The morning light is too bright, dim it",
        {
            "status": "needs_info",
            "actions": [{"device": "bedroom_lights", "property": "brightness", "value": None}],
            "missing": "actions[0].value",
            "question": "What brightness level would you like?",
            "scene": None,
        },
    ),
    (
        "I need to relax my back, turn on the bedroom fan",
        {
            "status": "complete",
            "actions": [{"device": "bedroom_fan", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
    (
        "We just got home, turn on the living room lights",
        {
            "status": "complete",
            "actions": [{"device": "living_room_lights", "property": "power", "value": "on"}],
            "missing": None, "question": None, "scene": None,
        },
    ),
]

hard_negative_examples = [make_example(h, g) for h, g in hard_negatives]


# ---------------------------------------------------------------------------
# 5. DISFLUENT SCENE TRIGGERS  (30 examples)
# ---------------------------------------------------------------------------
disfluent_scenes = [
    # bedtime disfluent
    ("uh, goodnight Ora", scene_complete("bedtime")),
    ("I'm going to... yeah bed, bedtime mode", scene_complete("bedtime")),
    ("um goodnight", scene_complete("bedtime")),
    ("like, bedtime I guess", scene_complete("bedtime")),
    ("ok so... goodnight", scene_complete("bedtime")),
    # morning disfluent
    ("morning\u2014 good morning", scene_complete("morning")),
    ("uh, good morning I think", scene_complete("morning")),
    ("hey, morning routine please", scene_complete("morning")),
    ("um yeah, morning mode", scene_complete("morning")),
    ("so, uh, good morning Ora", scene_complete("morning")),
    # movie_night disfluent
    ("hey can you, um, do the movie night thing", scene_complete("movie_night")),
    ("so uh movie time I guess", scene_complete("movie_night")),
    ("can we do... movie night?", scene_complete("movie_night")),
    ("like, movie night or whatever", scene_complete("movie_night")),
    ("umm let's do movie night", scene_complete("movie_night")),
    # away disfluent
    ("ok so, I'm leaving, uh, away mode", scene_complete("away")),
    ("we're... yeah we're heading out", scene_complete("away")),
    ("uh, going out now I think", scene_complete("away")),
    ("so like, I'm leaving now", scene_complete("away")),
    # dinner disfluent
    ("hey uh dinner time", scene_complete("dinner")),
    ("um, time to eat I think", scene_complete("dinner")),
    ("so... dinner time?", scene_complete("dinner")),
    # party disfluent
    ("like, party mode or whatever", scene_complete("party")),
    ("uh yeah party time", scene_complete("party")),
    ("so um, let's do party mode", scene_complete("party")),
    # focus disfluent
    ("ok, um, focus mode please", scene_complete("focus")),
    ("I need to, uh, concentrate, focus mode", scene_complete("focus")),
    ("so like, work mode I guess", scene_complete("focus")),
    # relax disfluent
    ("uh, time to chill I think", scene_complete("relax")),
    ("so... relax mode yeah", scene_complete("relax")),
]

disfluent_examples = [make_example(h, g) for h, g in disfluent_scenes]


# ---------------------------------------------------------------------------
# WRITE OUTPUT
# ---------------------------------------------------------------------------
all_examples = (
    direct_examples
    + scene_action_examples
    + ambiguous_examples
    + hard_negative_examples
    + disfluent_examples
)

out_dir = Path(__file__).resolve().parent.parent / "generated_v5"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "expanded_scenes.jsonl"

with open(out_path, "w") as f:
    for ex in all_examples:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

# ---------------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------------
print(f"Total examples written: {len(all_examples)}")
print()
print("Per-category breakdown:")
print(f"  1. Direct Scene Triggers:       {len(direct_examples)}")
print(f"  2. Scene + Additional Commands:  {len(scene_action_examples)}")
print(f"  3. Ambiguous / Unknown Scenes:   {len(ambiguous_examples)}")
print(f"  4. Hard Negatives (NOT a Scene): {len(hard_negative_examples)}")
print(f"  5. Disfluent Scene Triggers:     {len(disfluent_examples)}")
print()

# Scene distribution for direct triggers
print("Direct trigger distribution:")
for scene_name, phrases in sorted(DIRECT_SCENES.items()):
    print(f"  {scene_name}: {len(phrases)}")

print(f"\nOutput file: {out_path}")

"""Shared fixtures for training pipeline tests."""

import json
import os
import sys
import pytest
from pathlib import Path

# Add scripts/ to path so we can import from them
TRAINING_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = TRAINING_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import yaml


@pytest.fixture
def config():
    """Load the real config.yaml."""
    config_path = TRAINING_DIR / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@pytest.fixture
def training_dir():
    """Return the training directory path."""
    return TRAINING_DIR


@pytest.fixture
def seeds_dir():
    """Return the seeds directory path."""
    return TRAINING_DIR / "seeds"


# ============================================================
# Example fixtures for tool_call tests
# ============================================================

@pytest.fixture
def valid_tool_calculator():
    return {
        "user_input": "What's 5 plus 3",
        "category": "tool_calls",
        "expected_output": {
            "status": "complete",
            "tool": "calculator",
            "params": {"expression": "5 + 3"},
            "missing": None,
            "question": None,
            "speak": None,
        },
    }


@pytest.fixture
def valid_tool_timer():
    return {
        "user_input": "Set a timer for 10 minutes",
        "category": "tool_calls",
        "expected_output": {
            "status": "complete",
            "tool": "timer",
            "params": {"duration": "10 minutes"},
            "missing": None,
            "question": None,
            "speak": None,
        },
    }


@pytest.fixture
def valid_tool_alarm():
    return {
        "user_input": "Wake me up at 7 AM",
        "category": "tool_calls",
        "expected_output": {
            "status": "complete",
            "tool": "alarm",
            "params": {"time": "07:00", "label": "Wake up"},
            "missing": None,
            "question": None,
            "speak": None,
            "options": None,
        },
    }


@pytest.fixture
def valid_tool_converter():
    return {
        "user_input": "Convert 10 km to miles",
        "category": "tool_calls",
        "expected_output": {
            "status": "complete",
            "tool": "unit_converter",
            "params": {"value": 10, "from_unit": "km", "to_unit": "miles"},
            "missing": None,
            "question": None,
            "speak": None,
        },
    }


@pytest.fixture
def valid_tool_needs_info():
    return {
        "user_input": "Set a timer",
        "category": "tool_calls",
        "expected_output": {
            "status": "needs_info",
            "tool": "timer",
            "params": {},
            "missing": "duration",
            "question": "How long should I set the timer for?",
            "speak": None,
        },
    }


@pytest.fixture
def valid_tool_needs_confirmation():
    return {
        "user_input": "Set an alarm for 3",
        "category": "tool_calls",
        "expected_output": {
            "status": "needs_confirmation",
            "tool": "alarm",
            "params": {"time": None},
            "missing": None,
            "question": "Did you mean 3 AM or 3 PM?",
            "speak": None,
            "options": ["03:00", "15:00"],
        },
    }


@pytest.fixture
def valid_tool_error():
    return {
        "user_input": "What's the weather",
        "category": "tool_calls",
        "expected_output": {
            "status": "error",
            "tool": None,
            "params": {},
            "missing": None,
            "question": None,
            "speak": "I don't have a weather tool available yet.",
        },
    }


# ============================================================
# Example fixtures for device_command tests
# ============================================================

@pytest.fixture
def valid_device_single():
    return {
        "user_input": "Turn on the bedroom lights",
        "category": "device_commands",
        "expected_output": {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"}
            ],
        },
    }


@pytest.fixture
def valid_device_multi():
    return {
        "user_input": "Turn on the bedroom lights and lock the front door",
        "category": "device_commands",
        "expected_output": {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "front_door_lock", "property": "state", "value": "lock"},
            ],
        },
    }


@pytest.fixture
def valid_device_needs_info():
    return {
        "user_input": "Set the thermostat temperature",
        "category": "device_commands",
        "expected_output": {
            "status": "needs_info",
            "actions": [
                {"device": "thermostat", "property": "temperature", "value": None}
            ],
            "missing": "actions[0].value",
            "question": "What temperature for the thermostat?",
        },
    }


@pytest.fixture
def valid_device_cancelled():
    return {
        "user_input": "never mind",
        "category": "device_commands",
        "expected_output": {
            "status": "cancelled",
            "actions": [],
        },
    }


# ============================================================
# Example fixtures for conversation tests
# ============================================================

@pytest.fixture
def valid_conversation_simple():
    return {
        "user_input": "What's the capital of France?",
        "category": "conversation",
        "expected_output": {
            "say": "Paris is the capital of France.",
            "question": None,
            "continue_conversation": False,
            "cancelled": False,
        },
    }


@pytest.fixture
def valid_conversation_continue():
    return {
        "user_input": "Tell me about Paris",
        "category": "conversation",
        "expected_output": {
            "say": "Paris is the capital of France, known for the Eiffel Tower.",
            "question": "Would you like to know more?",
            "continue_conversation": True,
            "cancelled": False,
        },
    }


@pytest.fixture
def valid_conversation_cancelled():
    return {
        "user_input": "Stop",
        "category": "conversation",
        "expected_output": {
            "say": "",
            "question": None,
            "continue_conversation": False,
            "cancelled": True,
        },
    }

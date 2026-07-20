"""Tests for scripts/prepare.py — data preparation pipeline."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# Add scripts dir to path
SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import prepare  # noqa: E402


# ── Fixtures ────────────────────────────────────────────────────────────────


def _make_tool_example(user_input, tool="calculator", status="complete",
                       params=None, category="tool_calls"):
    """Create a tool-call training example."""
    return {
        "user_input": user_input,
        "expected_output": {
            "status": status,
            "tool": tool,
            "params": params or {"expression": "1+1"},
            "missing": None,
            "question": None,
            "speak": None,
        },
        "category": category,
    }


def _make_device_example(user_input, device="thermostat", prop="temperature",
                         value=22, status="complete", category="device_commands"):
    """Create a device-command training example."""
    return {
        "user_input": user_input,
        "expected_output": {
            "status": status,
            "actions": [{"device": device, "property": prop, "value": value}],
        },
        "category": category,
    }


def _make_convo_example(user_input, say="Hello!", question=None,
                        continue_conv=True, cancelled=False,
                        category="conversation"):
    """Create a conversation training example."""
    return {
        "user_input": user_input,
        "expected_output": {
            "say": say,
            "question": question,
            "continue_conversation": continue_conv,
            "cancelled": cancelled,
        },
        "category": category,
    }


def _make_edge_tool(user_input, status="error", speak="Not supported"):
    """Edge case in tool format."""
    return {
        "user_input": user_input,
        "expected_output": {
            "status": status,
            "tool": None,
            "params": {},
            "missing": None,
            "question": None,
            "speak": speak,
        },
        "category": "edge_cases",
    }


def _make_edge_device(user_input, status="needs_info",
                      question="Which device?"):
    """Edge case in device format."""
    return {
        "user_input": user_input,
        "expected_output": {
            "status": status,
            "actions": [{"device": None, "property": "power", "value": "on"}],
            "missing": "actions[0].device",
            "question": question,
        },
        "category": "edge_cases",
    }


# ── classify_example tests ──────────────────────────────────────────────────


class TestClassifyExample:
    """Tests for classify_example()."""

    def test_explicit_category_tool_calls(self):
        ex = _make_tool_example("what is 2+2")
        assert prepare.classify_example(ex) == "tool_calls"

    def test_explicit_category_device_commands(self):
        ex = _make_device_example("turn on lights")
        assert prepare.classify_example(ex) == "device_commands"

    def test_explicit_category_conversation(self):
        ex = _make_convo_example("hello")
        assert prepare.classify_example(ex) == "conversation"

    def test_explicit_category_edge_cases(self):
        ex = _make_edge_tool("play music")
        assert prepare.classify_example(ex) == "edge_cases"

    def test_infer_tool_from_structure(self):
        ex = _make_tool_example("calc 5+3")
        del ex["category"]
        assert prepare.classify_example(ex) == "tool_calls"

    def test_infer_device_from_structure(self):
        ex = _make_device_example("set temp")
        del ex["category"]
        assert prepare.classify_example(ex) == "device_commands"

    def test_infer_conversation_from_structure(self):
        ex = _make_convo_example("hi")
        del ex["category"]
        assert prepare.classify_example(ex) == "conversation"


# ── get_output_format tests ─────────────────────────────────────────────────


class TestGetOutputFormat:
    """Tests for get_output_format()."""

    def test_tool_format(self):
        ex = _make_tool_example("calc")
        assert prepare.get_output_format(ex) == "tool"

    def test_device_format(self):
        ex = _make_device_example("lights on")
        assert prepare.get_output_format(ex) == "device"

    def test_conversation_format(self):
        ex = _make_convo_example("hello")
        assert prepare.get_output_format(ex) == "conversation"

    def test_edge_case_tool_format(self):
        ex = _make_edge_tool("play music")
        assert prepare.get_output_format(ex) == "tool"

    def test_edge_case_device_format(self):
        ex = _make_edge_device("turn on the light")
        assert prepare.get_output_format(ex) == "device"


# ── exact_dedup tests ──────────────────────────────────────────────────────


class TestExactDedup:
    """Tests for exact_dedup()."""

    def test_no_duplicates(self):
        examples = [
            _make_tool_example("what is 2+2"),
            _make_tool_example("set a timer"),
            _make_tool_example("convert miles to km"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 3
        assert removed == 0

    def test_removes_exact_duplicates(self):
        examples = [
            _make_tool_example("what is 2+2"),
            _make_tool_example("what is 2+2"),
            _make_tool_example("what is 2+2"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 1
        assert removed == 2

    def test_case_insensitive(self):
        examples = [
            _make_tool_example("What Is 2+2"),
            _make_tool_example("what is 2+2"),
            _make_tool_example("WHAT IS 2+2"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 1
        assert removed == 2

    def test_strips_whitespace(self):
        examples = [
            _make_tool_example("  what is 2+2  "),
            _make_tool_example("what is 2+2"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 1
        assert removed == 1

    def test_keeps_first_occurrence(self):
        ex1 = _make_tool_example("what is 2+2")
        ex1["_marker"] = "first"
        ex2 = _make_tool_example("what is 2+2")
        ex2["_marker"] = "second"
        result, _ = prepare.exact_dedup([ex1, ex2])
        assert result[0]["_marker"] == "first"

    def test_different_inputs_preserved(self):
        examples = [
            _make_tool_example("what is 2+2"),
            _make_tool_example("what is 3+3"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 2
        assert removed == 0

    def test_cross_category_dedup(self):
        """Same user_input in different categories should still dedup."""
        examples = [
            _make_tool_example("hello"),
            _make_convo_example("hello"),
        ]
        result, removed = prepare.exact_dedup(examples)
        assert len(result) == 1
        assert removed == 1

    def test_empty_list(self):
        result, removed = prepare.exact_dedup([])
        assert len(result) == 0
        assert removed == 0


# ── semantic_dedup tests ────────────────────────────────────────────────────


class TestSemanticDedup:
    """Tests for semantic_dedup()."""

    def test_no_removal_below_threshold(self):
        examples = [
            _make_tool_example("calculate 5 plus 3"),
            _make_tool_example("set a timer for 10 minutes"),
            _make_tool_example("convert 5 miles to kilometers"),
        ]
        result, removed = prepare.semantic_dedup(examples, threshold=0.93)
        assert len(result) == 3
        assert removed == 0

    def test_removes_near_duplicates(self):
        """Very similar strings should be detected."""
        examples = [
            _make_tool_example("what is two hundred plus three hundred"),
            _make_tool_example("what is two hundred plus three hundred and one"),
            _make_tool_example("what is two hundred plus three hundred please"),
            _make_tool_example("set a timer for cooking pasta on the stove"),
        ]
        result, removed = prepare.semantic_dedup(examples, threshold=0.80)
        # At threshold 0.80, the near-identical calculator queries should dedup
        assert removed > 0
        assert len(result) < len(examples)

    def test_threshold_1_removes_nothing(self):
        """Threshold of 1.0 should disable semantic dedup."""
        examples = [
            _make_tool_example("hello hello hello"),
            _make_tool_example("hello hello hello world"),
        ]
        result, removed = prepare.semantic_dedup(examples, threshold=1.0)
        assert len(result) == 2
        assert removed == 0

    def test_dedup_within_category_only(self):
        """Semantic dedup only compares within the same category."""
        examples = [
            _make_tool_example("what is the temperature"),
            _make_convo_example("what is the temperature"),
        ]
        # These are in different categories, so both should be kept
        # even if very similar
        result, removed = prepare.semantic_dedup(examples, threshold=0.50)
        assert len(result) == 2
        assert removed == 0

    def test_single_example(self):
        examples = [_make_tool_example("hello")]
        result, removed = prepare.semantic_dedup(examples, threshold=0.93)
        assert len(result) == 1
        assert removed == 0

    def test_empty_list(self):
        result, removed = prepare.semantic_dedup([], threshold=0.93)
        assert len(result) == 0
        assert removed == 0


# ── format_chatml tests ─────────────────────────────────────────────────────


class TestFormatChatml:
    """Tests for format_chatml()."""

    SYSTEM_PROMPTS = {
        "tool": "You are a tool parser.",
        "device": "You are a device controller.",
        "conversation": "You are Ora.",
    }

    def test_tool_call_format(self):
        ex = _make_tool_example("what is 2+2")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)

        assert "conversations" in result
        assert len(result["conversations"]) == 3

        system_msg = result["conversations"][0]
        assert system_msg["from"] == "system"
        assert system_msg["value"] == "You are a tool parser."

        human_msg = result["conversations"][1]
        assert human_msg["from"] == "human"
        assert human_msg["value"] == "what is 2+2"

        gpt_msg = result["conversations"][2]
        assert gpt_msg["from"] == "gpt"
        # Should be valid JSON
        parsed = json.loads(gpt_msg["value"])
        assert parsed["tool"] == "calculator"

    def test_device_command_format(self):
        ex = _make_device_example("set thermostat to 22")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)

        system_msg = result["conversations"][0]
        assert system_msg["value"] == "You are a device controller."

        gpt_msg = result["conversations"][2]
        parsed = json.loads(gpt_msg["value"])
        assert "actions" in parsed

    def test_conversation_format(self):
        ex = _make_convo_example("hello there")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)

        system_msg = result["conversations"][0]
        assert system_msg["value"] == "You are Ora."

        gpt_msg = result["conversations"][2]
        parsed = json.loads(gpt_msg["value"])
        assert "say" in parsed

    def test_edge_case_tool_gets_tool_prompt(self):
        ex = _make_edge_tool("play music")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)
        assert result["conversations"][0]["value"] == "You are a tool parser."

    def test_edge_case_device_gets_device_prompt(self):
        ex = _make_edge_device("turn on the light")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)
        assert result["conversations"][0]["value"] == "You are a device controller."

    def test_assistant_response_is_compact_json(self):
        ex = _make_tool_example("calc 1+1")
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)
        resp = result["conversations"][2]["value"]
        # Compact JSON: no spaces after separators
        assert ": " not in resp or '": ' not in resp
        # But still valid JSON
        json.loads(resp)

    def test_preserves_unicode_in_response(self):
        ex = _make_convo_example("tell me about Japan",
                                  say="Japan is an island nation.",
                                  question=None)
        result = prepare.format_chatml(ex, self.SYSTEM_PROMPTS)
        resp = result["conversations"][2]["value"]
        assert "Japan" in resp


# ── stratified_split tests ──────────────────────────────────────────────────


class TestStratifiedSplit:
    """Tests for stratified_split().

    Uses diverse user_input strings that won't cluster together, to test
    the cluster-aware split logic properly.
    """

    # Diverse tool inputs that are distinct from each other
    _TOOL_INPUTS = [
        "calculate the square root of ninety nine",
        "set an alarm for tomorrow morning",
        "how many pounds in a kilogram",
        "start a timer for fifteen minutes",
        "cancel the meeting alarm",
        "what alarms do I have active",
        "convert fifty miles to kilometers",
        "help me with the timer tool",
        "divide three hundred by seventeen",
        "wake me up at six thirty",
        "how do I use the calculator",
        "list all my running timers",
        "change forty degrees celsius to fahrenheit",
        "set a countdown for two hours",
        "remove the gym alarm please",
        "multiply eight by thirteen",
        "alarm at midnight tonight",
        "how many ounces in a liter",
        "begin a five minute countdown",
        "show me my scheduled alarms",
    ]
    _DEVICE_INPUTS = [
        "turn on the kitchen lights",
        "set thermostat to twenty two degrees",
        "lock the front door",
        "change the TV input to HDMI",
        "dim the bedroom lights to fifty percent",
        "open the garage door",
        "turn off the living room fan",
        "set speaker volume to forty",
        "preheat the oven to two hundred",
        "start the coffee maker",
        "set bedroom AC to cool mode",
        "increase the fan speed to four",
        "turn the hallway lights blue",
        "close the garage door please",
        "adjust the fridge temperature",
    ]
    _CONVO_INPUTS = [
        "what is the capital of France",
        "tell me a joke",
        "how does photosynthesis work",
        "recommend a good science fiction novel",
        "never mind forget about it",
        "thanks that was really helpful",
        "what year was the moon landing",
        "explain quantum mechanics simply",
        "goodbye see you later",
        "who painted the Mona Lisa",
        "what is the speed of light",
        "how tall is the Eiffel Tower",
        "cancel that request please",
        "suggest a recipe for dinner tonight",
        "tell me about ancient Egyptian history",
        "I appreciate your help bye",
        "what causes earthquakes to happen",
        "describe how a combustion engine works",
        "stop talking right now",
        "interesting can you tell me more",
    ]
    _EDGE_INPUTS = [
        "play my favorite song on Spotify",
        "what is the weather forecast for tomorrow",
        "send a text message to John",
        "navigate to the nearest gas station",
        "set the brightness to nine hundred percent",
        "turn on the blender in the garage",
        "xyzzy fnord gibberish",
        "set the temperature and also calculate twelve times five",
        "remind me to buy groceries at noon",
        "book a flight to Tokyo next week",
    ]

    def _make_mixed_examples(self, n_tools=20, n_devices=15,
                              n_convo=20, n_edge=10):
        examples = []
        for i in range(min(n_tools, len(self._TOOL_INPUTS))):
            examples.append(_make_tool_example(self._TOOL_INPUTS[i]))
        # If more needed than available, add numbered suffixes
        for i in range(len(self._TOOL_INPUTS), n_tools):
            examples.append(_make_tool_example(
                f"compute {i * 7} plus {i * 13} minus {i * 3}"))
        for i in range(min(n_devices, len(self._DEVICE_INPUTS))):
            examples.append(_make_device_example(self._DEVICE_INPUTS[i]))
        for i in range(len(self._DEVICE_INPUTS), n_devices):
            examples.append(_make_device_example(
                f"set the room {i} temperature to {20 + i}"))
        for i in range(min(n_convo, len(self._CONVO_INPUTS))):
            examples.append(_make_convo_example(self._CONVO_INPUTS[i]))
        for i in range(len(self._CONVO_INPUTS), n_convo):
            examples.append(_make_convo_example(
                f"tell me about topic number {i * 17} in world history"))
        for i in range(min(n_edge, len(self._EDGE_INPUTS))):
            examples.append(_make_edge_tool(self._EDGE_INPUTS[i]))
        for i in range(len(self._EDGE_INPUTS), n_edge):
            examples.append(_make_edge_tool(
                f"impossible request variant {i * 11}"))
        return examples

    def test_total_preserved(self):
        examples = self._make_mixed_examples()
        train, val = prepare.stratified_split(examples, val_ratio=0.1)
        assert len(train) + len(val) == len(examples)

    def test_val_ratio_approximately_correct(self):
        examples = self._make_mixed_examples(
            n_tools=100, n_devices=80, n_convo=100, n_edge=50
        )
        train, val = prepare.stratified_split(examples, val_ratio=0.1)
        actual_ratio = len(val) / len(examples)
        assert 0.05 <= actual_ratio <= 0.20  # Cluster-aware splits may vary

    def test_all_categories_in_both_splits(self):
        examples = self._make_mixed_examples()
        for ex in examples:
            ex["_category"] = prepare.classify_example(ex)
        train, val = prepare.stratified_split(examples, val_ratio=0.2)

        train_cats = set(prepare.classify_example(ex) for ex in train)
        val_cats = set(prepare.classify_example(ex) for ex in val)

        assert "tool_calls" in train_cats
        assert "device_commands" in train_cats
        assert "conversation" in train_cats
        assert "edge_cases" in train_cats
        assert "tool_calls" in val_cats
        assert "device_commands" in val_cats
        assert "conversation" in val_cats
        assert "edge_cases" in val_cats

    def test_reproducible_with_same_seed(self):
        examples = self._make_mixed_examples()
        train1, val1 = prepare.stratified_split(examples, seed=42)
        train2, val2 = prepare.stratified_split(examples, seed=42)

        def get_inputs(lst):
            return sorted([
                ex["conversations"][1]["value"]
                if "conversations" in ex else ex["user_input"]
                for ex in lst
            ])
        assert get_inputs(train1) == get_inputs(train2)

    def test_different_seeds_different_splits(self):
        examples = self._make_mixed_examples(n_tools=50, n_devices=50,
                                              n_convo=50, n_edge=50)
        _, val1 = prepare.stratified_split(examples, seed=42)
        _, val2 = prepare.stratified_split(examples, seed=123)

        def get_inputs(lst):
            return sorted([
                ex["conversations"][1]["value"]
                if "conversations" in ex else ex["user_input"]
                for ex in lst
            ])
        # Very unlikely to be exactly the same with different seeds
        assert get_inputs(val1) != get_inputs(val2)

    def test_minimum_one_val_per_category(self):
        """Even with very few examples, each category gets at least 1 in val."""
        examples = [
            _make_tool_example("calculate seventy times fourteen"),
            _make_tool_example("set alarm for nine AM"),
            _make_tool_example("convert miles to kilometers"),
            _make_device_example("turn on the kitchen lights"),
            _make_device_example("lock the front door now"),
            _make_convo_example("what is the capital of France"),
            _make_convo_example("tell me a joke please"),
            _make_edge_tool("play my favorite song"),
            _make_edge_tool("what is the weather today"),
        ]
        train, val = prepare.stratified_split(examples, val_ratio=0.1)
        val_cats = [prepare.classify_example(ex) for ex in val]
        assert "tool_calls" in val_cats
        assert "device_commands" in val_cats
        assert "conversation" in val_cats
        assert "edge_cases" in val_cats


# ── save_jsonl tests ────────────────────────────────────────────────────────


class TestSaveJsonl:
    """Tests for save_jsonl()."""

    def test_saves_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            examples = [
                {"conversations": [{"from": "system", "value": "sys"}]},
                {"conversations": [{"from": "human", "value": "hi"}]},
            ]
            prepare.save_jsonl(examples, path)

            assert path.exists()
            with open(path) as f:
                lines = [l.strip() for l in f if l.strip()]
            assert len(lines) == 2
            for line in lines:
                obj = json.loads(line)
                assert "conversations" in obj

    def test_creates_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sub" / "dir" / "test.jsonl"
            prepare.save_jsonl([{"a": 1}], path)
            assert path.exists()


# ── Integration-style tests ─────────────────────────────────────────────────


class TestIntegration:
    """End-to-end-style tests combining multiple steps."""

    def test_full_pipeline_small(self):
        """Run the full pipeline on a small synthetic dataset."""
        examples = [
            # Tool calls
            _make_tool_example("what is 2 plus 2"),
            _make_tool_example("what is 2 plus 2"),  # exact dup
            _make_tool_example("calculate 5 times 3"),
            _make_tool_example("set a timer for 5 minutes"),
            _make_tool_example("set alarm for 7 AM"),
            _make_tool_example("convert 5 miles to km"),
            # Device commands
            _make_device_example("turn on the lights"),
            _make_device_example("turn on the lights"),  # exact dup
            _make_device_example("set thermostat to 22"),
            _make_device_example("lock the front door"),
            _make_device_example("dim bedroom lights to 50"),
            # Conversation
            _make_convo_example("hello there"),
            _make_convo_example("who painted the Mona Lisa"),
            _make_convo_example("who painted the mona lisa"),  # case dup
            _make_convo_example("what is the largest ocean"),
            _make_convo_example("tell me a joke"),
            # Edge cases
            _make_edge_tool("play some music"),
            _make_edge_tool("what is the weather"),
            _make_edge_device("turn on the light"),
        ]

        # Step 1: exact dedup
        deduped, exact_removed = prepare.exact_dedup(examples)
        assert exact_removed == 3  # 2+2, lights, mona lisa
        assert len(deduped) == 16

        # Step 2: semantic dedup (skip in this test — tested separately)

        # Step 3: format
        system_prompts = {
            "tool": "tool system",
            "device": "device system",
            "conversation": "convo system",
        }
        formatted = []
        for ex in deduped:
            chatml = prepare.format_chatml(ex, system_prompts)
            chatml["_category"] = prepare.classify_example(ex)
            formatted.append(chatml)

        assert len(formatted) == 16

        # Verify format
        for item in formatted:
            assert len(item["conversations"]) == 3
            assert item["conversations"][0]["from"] == "system"
            assert item["conversations"][1]["from"] == "human"
            assert item["conversations"][2]["from"] == "gpt"
            # Assistant response is valid JSON
            json.loads(item["conversations"][2]["value"])

        # Step 4: split
        train, val = prepare.stratified_split(formatted, val_ratio=0.2, seed=42)
        assert len(train) + len(val) == 16

    def test_edge_cases_get_correct_system_prompt(self):
        """Edge cases should get the system prompt matching their output format."""
        system_prompts = {
            "tool": "TOOL_PROMPT",
            "device": "DEVICE_PROMPT",
            "conversation": "CONVO_PROMPT",
        }

        tool_edge = _make_edge_tool("play music")
        device_edge = _make_edge_device("turn on the light")

        tool_result = prepare.format_chatml(tool_edge, system_prompts)
        device_result = prepare.format_chatml(device_edge, system_prompts)

        assert tool_result["conversations"][0]["value"] == "TOOL_PROMPT"
        assert device_result["conversations"][0]["value"] == "DEVICE_PROMPT"

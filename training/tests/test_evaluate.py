"""Tests for evaluate.py — model evaluation on validation set."""

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch, MagicMock, call

import pytest

# Add scripts/ to path
TRAINING_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = TRAINING_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate


# ============================================================
# Helpers to build mlx-lm chat format examples
# ============================================================

def make_example(system: str, user: str, assistant: str) -> dict:
    """Build a chat-format example dict."""
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def make_tool_example(user: str, output: dict, system: str = "tool system") -> dict:
    return make_example(system, user, json.dumps(output))


def make_device_example(user: str, output: dict, system: str = "device system") -> dict:
    return make_example(system, user, json.dumps(output))


def make_conversation_example(user: str, output: dict, system: str = "conv system") -> dict:
    return make_example(system, user, json.dumps(output))


# ============================================================
# Tests for categorize_example
# ============================================================

class TestCategorizeExample:
    """Test categorization of examples by output structure."""

    def test_tool_call(self):
        ex = make_tool_example("calc", {
            "status": "complete", "tool": "calculator",
            "params": {"expression": "1+1"},
        })
        assert evaluate.categorize_example(ex) == "tool_calls"

    def test_device_command(self):
        ex = make_device_example("lights on", {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "on"}],
        })
        assert evaluate.categorize_example(ex) == "device_commands"

    def test_conversation(self):
        ex = make_conversation_example("hello", {
            "say": "Hello! How can I help?",
            "continue_conversation": True,
            "cancelled": False,
        })
        assert evaluate.categorize_example(ex) == "conversation"

    def test_edge_case_no_match(self):
        """An output with none of the signature keys is 'edge_cases'."""
        ex = make_example("sys", "user", json.dumps({"status": "error"}))
        assert evaluate.categorize_example(ex) == "edge_cases"

    def test_invalid_json_returns_unknown(self):
        """Non-JSON assistant content returns 'unknown'."""
        ex = make_example("sys", "user", "this is not json at all")
        assert evaluate.categorize_example(ex) == "unknown"

    def test_tool_takes_priority_over_actions(self):
        """If both 'tool' and 'actions' exist, 'say' would be checked first,
        but tool comes before actions in the if-chain."""
        # This tests the elif ordering: say → tool → actions → edge_cases
        ex = make_example("sys", "user", json.dumps({
            "tool": "timer", "actions": []
        }))
        assert evaluate.categorize_example(ex) == "tool_calls"

    def test_say_takes_priority_over_tool(self):
        """If 'say' exists, it's classified as conversation even if 'tool' exists."""
        ex = make_example("sys", "user", json.dumps({
            "say": "hi", "tool": "timer"
        }))
        assert evaluate.categorize_example(ex) == "conversation"

    def test_missing_messages_key(self):
        """Example without 'messages' key returns 'unknown'."""
        assert evaluate.categorize_example({}) == "unknown"

    def test_empty_messages_list(self):
        """Example with empty messages list returns 'unknown'."""
        assert evaluate.categorize_example({"messages": []}) == "unknown"


# ============================================================
# Tests for parse_json_response
# ============================================================

class TestParseJsonResponse:
    """Test JSON extraction from model responses."""

    def test_clean_json(self):
        text = '{"status": "complete", "tool": "timer"}'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["status"] == "complete"
        assert parsed["tool"] == "timer"

    def test_json_with_whitespace(self):
        text = '  \n  {"status": "complete"}  \n  '
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["status"] == "complete"

    def test_json_in_markdown_code_block(self):
        text = '```json\n{"status": "complete", "tool": "calculator"}\n```'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["tool"] == "calculator"

    def test_json_in_markdown_no_lang(self):
        text = '```\n{"status": "complete"}\n```'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True

    def test_json_with_preamble(self):
        """Model outputs text before JSON."""
        text = 'Here is my response:\n{"status": "complete", "tool": "alarm"}'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["tool"] == "alarm"

    def test_json_with_trailing_text(self):
        """Model outputs text after JSON."""
        text = '{"status": "complete"}\nSome trailing text.'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True

    def test_trailing_comma_fix(self):
        """Should fix common trailing comma issue."""
        text = '{"status": "complete", "tool": "timer",}'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["tool"] == "timer"

    def test_nested_trailing_comma(self):
        """Trailing comma inside nested object."""
        text = '{"params": {"expression": "1+1",}}'
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert parsed["params"]["expression"] == "1+1"

    def test_no_json(self):
        """No JSON in the response at all."""
        text = "I'm sorry, I can't do that."
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is False
        assert parsed is None

    def test_empty_string(self):
        parsed, valid = evaluate.parse_json_response("")
        assert valid is False
        assert parsed is None

    def test_malformed_json(self):
        """Completely broken JSON that can't be fixed."""
        text = '{"status": "complete", "tool": '
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is False
        assert parsed is None

    def test_nested_json_objects(self):
        """JSON with nested objects (actions array)."""
        text = json.dumps({
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"}
            ]
        })
        parsed, valid = evaluate.parse_json_response(text)
        assert valid is True
        assert len(parsed["actions"]) == 1
        assert parsed["actions"][0]["device"] == "bedroom_lights"

    def test_multiple_json_objects(self):
        """Multiple JSON objects in text — should attempt to parse outer boundaries."""
        text = '{"a": 1} some text {"b": 2}'
        parsed, valid = evaluate.parse_json_response(text)
        # First { to last } includes both — probably fails to parse
        # Either way, should not crash
        assert isinstance(valid, bool)


# ============================================================
# Tests for get_expected_keys
# ============================================================

class TestGetExpectedKeys:
    """Test expected key sets per category."""

    def test_tool_calls(self):
        keys = evaluate.get_expected_keys("tool_calls")
        assert "status" in keys
        assert "tool" in keys
        assert "params" in keys

    def test_device_commands(self):
        keys = evaluate.get_expected_keys("device_commands")
        assert "status" in keys
        assert "actions" in keys

    def test_conversation(self):
        keys = evaluate.get_expected_keys("conversation")
        assert "say" in keys
        assert "continue_conversation" in keys
        assert "cancelled" in keys

    def test_unknown_category(self):
        keys = evaluate.get_expected_keys("unknown")
        assert keys == set()

    def test_edge_cases_returns_empty(self):
        keys = evaluate.get_expected_keys("edge_cases")
        assert keys == set()


# ============================================================
# Tests for compare_outputs — tool_calls
# ============================================================

class TestCompareOutputsToolCalls:
    """Test field-level comparison for tool call outputs."""

    def test_exact_match(self):
        expected = {
            "status": "complete", "tool": "calculator",
            "params": {"expression": "5 + 3"},
        }
        actual = {
            "status": "complete", "tool": "calculator",
            "params": {"expression": "5 + 3"},
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["status"] is True
        assert results["tool"] is True
        assert results["params_keys"] is True
        assert results["params_values"] == 1.0

    def test_wrong_tool(self):
        expected = {"status": "complete", "tool": "calculator", "params": {}}
        actual = {"status": "complete", "tool": "timer", "params": {}}
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["status"] is True
        assert results["tool"] is False

    def test_wrong_status(self):
        expected = {"status": "complete", "tool": "timer", "params": {"duration": "10 minutes"}}
        actual = {"status": "needs_info", "tool": "timer", "params": {}}
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["status"] is False
        assert results["tool"] is True

    def test_partial_params(self):
        expected = {
            "status": "complete", "tool": "unit_converter",
            "params": {"value": 10, "from_unit": "km", "to_unit": "miles"},
        }
        actual = {
            "status": "complete", "tool": "unit_converter",
            "params": {"value": 10, "from_unit": "km"},  # missing to_unit
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["params_keys"] is False
        assert results["params_values"] == pytest.approx(2.0 / 3.0)

    def test_case_insensitive_param_match(self):
        """String comparison should be case-insensitive."""
        expected = {
            "status": "complete", "tool": "timer",
            "params": {"duration": "10 Minutes"},
        }
        actual = {
            "status": "complete", "tool": "timer",
            "params": {"duration": "10 minutes"},
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["params_values"] == 1.0

    def test_needs_info_fields(self):
        expected = {
            "status": "needs_info", "tool": "timer",
            "params": {}, "missing": "duration",
            "question": "How long?",
        }
        actual = {
            "status": "needs_info", "tool": "timer",
            "params": {}, "missing": "duration",
            "question": "How long should I set the timer for?",
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["has_question"] is True
        assert results["has_missing"] is True

    def test_needs_info_missing_question(self):
        expected = {
            "status": "needs_info", "tool": "timer",
            "params": {}, "missing": "duration", "question": "How long?",
        }
        actual = {
            "status": "needs_info", "tool": "timer",
            "params": {}, "missing": "duration",
            # no question
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["has_question"] is False

    def test_empty_params(self):
        expected = {"status": "complete", "tool": "list_timers", "params": {}}
        actual = {"status": "complete", "tool": "list_timers", "params": {}}
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["params_keys"] is True
        # Both empty params => perfect match
        assert results["params_values"] == 1.0

    def test_none_params_handling(self):
        """Both None params should compare gracefully."""
        expected = {"status": "complete", "tool": "list_timers", "params": None}
        actual = {"status": "complete", "tool": "list_timers", "params": None}
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        # params or {} => both become {}
        assert results["params_keys"] is True

    def test_none_vs_string_no_false_match(self):
        """None param value should NOT match the string 'none'."""
        expected = {
            "status": "complete", "tool": "timer",
            "params": {"label": None},
        }
        actual = {
            "status": "complete", "tool": "timer",
            "params": {"label": "none"},
        }
        results = evaluate.compare_outputs(expected, actual, "tool_calls")
        assert results["params_values"] == 0.0


# ============================================================
# Tests for compare_outputs — device_commands
# ============================================================

class TestCompareOutputsDeviceCommands:
    """Test field-level comparison for device command outputs."""

    def test_single_action_match(self):
        expected = {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "on"}],
        }
        actual = {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "on"}],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["status"] is True
        assert results["action_count"] is True
        assert results["action_accuracy"] == 1.0

    def test_wrong_device(self):
        expected = {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "on"}],
        }
        actual = {
            "status": "complete",
            "actions": [{"device": "living_room_lights", "property": "power", "value": "on"}],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_accuracy"] == 0.0

    def test_multiple_actions(self):
        expected = {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "thermostat", "property": "temperature", "value": 72},
            ],
        }
        actual = {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "thermostat", "property": "temperature", "value": 72},
            ],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_count"] is True
        assert results["action_accuracy"] == 1.0

    def test_wrong_action_count(self):
        expected = {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "thermostat", "property": "temperature", "value": 72},
            ],
        }
        actual = {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
            ],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_count"] is False
        assert results["action_accuracy"] == 0.5

    def test_case_insensitive_value(self):
        expected = {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "ON"}],
        }
        actual = {
            "status": "complete",
            "actions": [{"device": "bedroom_lights", "property": "power", "value": "on"}],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_accuracy"] == 1.0

    def test_empty_actions(self):
        expected = {"status": "cancelled", "actions": []}
        actual = {"status": "cancelled", "actions": []}
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_count"] is True
        assert results["action_accuracy"] == 1.0  # 0/0 => 1.0

    def test_none_value_match(self):
        expected = {
            "status": "needs_info",
            "actions": [{"device": "thermostat", "property": "temperature", "value": None}],
        }
        actual = {
            "status": "needs_info",
            "actions": [{"device": "thermostat", "property": "temperature", "value": None}],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_accuracy"] == 1.0

    def test_needs_info_question(self):
        expected = {
            "status": "needs_info",
            "actions": [{"device": "thermostat", "property": "temperature", "value": None}],
            "question": "What temp?",
        }
        actual = {
            "status": "needs_info",
            "actions": [{"device": "thermostat", "property": "temperature", "value": None}],
            "question": "What temperature do you want?",
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["has_question"] is True

    def test_needs_info_missing_question(self):
        expected = {
            "status": "needs_info",
            "actions": [], "question": "Which device?",
        }
        actual = {
            "status": "needs_info",
            "actions": [],
            # no question
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["has_question"] is False

    def test_actions_order_independent(self):
        """Actions in different order should still match."""
        expected = {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"},
                {"device": "thermostat", "property": "temperature", "value": 72},
            ],
        }
        actual = {
            "status": "complete",
            "actions": [
                {"device": "thermostat", "property": "temperature", "value": 72},
                {"device": "bedroom_lights", "property": "power", "value": "on"},
            ],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_accuracy"] == 1.0

    def test_none_value_no_false_match_device(self):
        """None device value should not match the string 'none'."""
        expected = {
            "status": "complete",
            "actions": [{"device": "thermostat", "property": "temperature", "value": None}],
        }
        actual = {
            "status": "complete",
            "actions": [{"device": "thermostat", "property": "temperature", "value": "none"}],
        }
        results = evaluate.compare_outputs(expected, actual, "device_commands")
        assert results["action_accuracy"] == 0.0


# ============================================================
# Tests for compare_outputs — conversation
# ============================================================

class TestCompareOutputsConversation:
    """Test field-level comparison for conversation outputs."""

    def test_matching_flags(self):
        expected = {
            "say": "Paris is the capital of France.",
            "continue_conversation": False, "cancelled": False,
        }
        actual = {
            "say": "Paris is the capital of France.",
            "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["has_say"] is True
        assert results["continue_conversation"] is True
        assert results["cancelled"] is True

    def test_different_say_text_still_has_say(self):
        """We don't compare exact 'say' text — only check it exists and is a string."""
        expected = {
            "say": "Paris is the capital.",
            "continue_conversation": False, "cancelled": False,
        }
        actual = {
            "say": "The capital of France is Paris.",
            "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["has_say"] is True

    def test_wrong_continue_flag(self):
        expected = {
            "say": "hello", "continue_conversation": True, "cancelled": False,
        }
        actual = {
            "say": "hello", "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["continue_conversation"] is False

    def test_wrong_cancelled_flag(self):
        expected = {
            "say": "", "continue_conversation": False, "cancelled": True,
        }
        actual = {
            "say": "", "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["cancelled"] is False

    def test_missing_say_key(self):
        expected = {
            "say": "hi", "continue_conversation": False, "cancelled": False,
        }
        actual = {
            "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["has_say"] is False

    def test_say_not_string(self):
        """If say is not a string, has_say should be False."""
        expected = {
            "say": "hi", "continue_conversation": False, "cancelled": False,
        }
        actual = {
            "say": 42, "continue_conversation": False, "cancelled": False,
        }
        results = evaluate.compare_outputs(expected, actual, "conversation")
        assert results["has_say"] is False


# ============================================================
# Tests for compare_outputs — edge_cases
# ============================================================

class TestCompareOutputsEdgeCases:
    """Test edge_cases category routing based on output keys."""

    def test_edge_case_with_tool_key(self):
        """Edge case that has 'tool' key should use tool comparison path."""
        expected = {"status": "error", "tool": None, "params": {}}
        actual = {"status": "error", "tool": None, "params": {}}
        results = evaluate.compare_outputs(expected, actual, "edge_cases")
        assert results["status"] is True
        assert results["tool"] is True

    def test_edge_case_with_actions_key(self):
        """Edge case that has 'actions' key should use device comparison path."""
        expected = {"status": "cancelled", "actions": []}
        actual = {"status": "cancelled", "actions": []}
        results = evaluate.compare_outputs(expected, actual, "edge_cases")
        assert results["status"] is True
        assert results["action_count"] is True

    def test_edge_case_with_say_key(self):
        """Edge case that has 'say' key should use conversation path."""
        expected = {"say": "I don't understand", "continue_conversation": False, "cancelled": False}
        actual = {"say": "Sorry, I can't help with that", "continue_conversation": False, "cancelled": False}
        results = evaluate.compare_outputs(expected, actual, "edge_cases")
        assert results["has_say"] is True


# ============================================================
# Tests for load_val_examples
# ============================================================

class TestLoadValExamples:
    """Test loading validation examples from JSONL."""

    def test_loads_all(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        examples = [
            make_tool_example("calc", {"status": "complete", "tool": "calculator", "params": {}}),
            make_device_example("light", {"status": "complete", "actions": []}),
            make_conversation_example("hi", {"say": "hello", "continue_conversation": False, "cancelled": False}),
        ]
        path.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        loaded = evaluate.load_val_examples(path)
        assert len(loaded) == 3

    def test_limit(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        examples = [
            make_tool_example(f"input_{i}", {"status": "complete", "tool": "timer", "params": {}})
            for i in range(10)
        ]
        path.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        loaded = evaluate.load_val_examples(path, limit=3)
        assert len(loaded) == 3

    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        ex = make_tool_example("calc", {"status": "complete", "tool": "calc", "params": {}})
        path.write_text(json.dumps(ex) + "\n\n\n" + json.dumps(ex) + "\n")

        loaded = evaluate.load_val_examples(path)
        assert len(loaded) == 2

    def test_limit_zero_means_all(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        examples = [
            make_tool_example(f"input_{i}", {"status": "complete", "tool": "timer", "params": {}})
            for i in range(5)
        ]
        path.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        loaded = evaluate.load_val_examples(path, limit=0)
        assert len(loaded) == 5

    def test_corrupt_jsonl_skipped(self, tmp_path, capsys):
        """Corrupt JSON lines should be skipped with a warning."""
        path = tmp_path / "valid.jsonl"
        good = make_tool_example("calc", {"status": "complete", "tool": "calc", "params": {}})
        path.write_text(
            json.dumps(good) + "\n"
            + "this is not json\n"
            + json.dumps(good) + "\n"
        )
        loaded = evaluate.load_val_examples(path)
        assert len(loaded) == 2
        captured = capsys.readouterr()
        assert "WARNING" in captured.out


# ============================================================
# Tests for run_evaluation
# ============================================================

class TestRunEvaluation:
    """Test the main evaluation loop."""

    def _make_infer_fn(self, responses: list):
        """Create an inference function that returns pre-set responses."""
        idx = [0]

        def infer_fn(system_prompt, user_input, max_tokens):
            if idx[0] < len(responses):
                resp = responses[idx[0]]
            else:
                resp = '{"status": "error"}'
            idx[0] += 1
            return resp

        return infer_fn

    def test_perfect_eval(self):
        """All exact matches should give 100% on all metrics."""
        tool_output = {"status": "complete", "tool": "calculator", "params": {"expression": "1+1"}}
        examples = [make_tool_example("calc", tool_output)]
        infer_fn = self._make_infer_fn([json.dumps(tool_output)])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["total"] == 1
        assert results["json_valid"] == 1
        assert results["schema_match"] == 1
        assert results["exact_match"] == 1

    def test_invalid_json_response(self):
        """Non-JSON response should count as json_valid=0."""
        tool_output = {"status": "complete", "tool": "timer", "params": {}}
        examples = [make_tool_example("set timer", tool_output)]
        infer_fn = self._make_infer_fn(["not json at all"])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["json_valid"] == 0
        assert results["schema_match"] == 0
        assert results["exact_match"] == 0

    def test_valid_json_wrong_schema(self):
        """Valid JSON but with wrong keys should be json_valid but not schema_match."""
        expected = {"status": "complete", "tool": "timer", "params": {}}
        actual = {"say": "hello"}  # conversation schema, not tool schema
        examples = [make_tool_example("timer", expected)]
        infer_fn = self._make_infer_fn([json.dumps(actual)])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["json_valid"] == 1
        assert results["schema_match"] == 0

    def test_schema_match_but_not_exact(self):
        """Right schema but different values should be schema_match but not exact."""
        expected = {"status": "complete", "tool": "timer", "params": {"duration": "10 minutes"}}
        actual = {"status": "complete", "tool": "timer", "params": {"duration": "5 minutes"}}
        examples = [make_tool_example("timer", expected)]
        infer_fn = self._make_infer_fn([json.dumps(actual)])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["json_valid"] == 1
        assert results["schema_match"] == 1
        assert results["exact_match"] == 0

    def test_inference_error_counted(self):
        """Exception during inference should be logged as an error."""
        examples = [make_tool_example("calc", {"status": "complete", "tool": "calc", "params": {}})]

        def error_fn(system_prompt, user_input, max_tokens):
            raise RuntimeError("connection failed")

        results = evaluate.run_evaluation(examples, error_fn, MagicMock())
        assert len(results["errors"]) == 1
        assert "connection failed" in results["errors"][0]["error"]

    def test_multiple_categories(self):
        """Evaluation should track per-category metrics."""
        tool_out = {"status": "complete", "tool": "timer", "params": {"duration": "10 min"}}
        device_out = {"status": "complete", "actions": [{"device": "lights", "property": "power", "value": "on"}]}
        conv_out = {"say": "hello", "continue_conversation": False, "cancelled": False}

        examples = [
            make_tool_example("timer", tool_out),
            make_device_example("lights on", device_out),
            make_conversation_example("hi", conv_out),
        ]
        responses = [json.dumps(tool_out), json.dumps(device_out), json.dumps(conv_out)]
        infer_fn = self._make_infer_fn(responses)

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["total"] == 3
        assert results["json_valid"] == 3
        assert results["exact_match"] == 3
        assert "tool_calls" in results["by_category"]
        assert "device_commands" in results["by_category"]
        assert "conversation" in results["by_category"]

    def test_max_tokens_per_category(self):
        """Inference function should receive correct max_tokens per category."""
        tool_out = {"status": "complete", "tool": "timer", "params": {}}
        device_out = {"status": "complete", "actions": []}
        conv_out = {"say": "hi", "continue_conversation": False, "cancelled": False}

        examples = [
            make_tool_example("timer", tool_out),
            make_device_example("lights", device_out),
            make_conversation_example("hi", conv_out),
        ]

        max_tokens_seen = []

        def tracking_fn(system_prompt, user_input, max_tokens):
            max_tokens_seen.append(max_tokens)
            return '{"status": "complete"}'

        evaluate.run_evaluation(examples, tracking_fn, MagicMock())
        assert max_tokens_seen[0] == 200   # tool_calls
        assert max_tokens_seen[1] == 256   # device_commands
        assert max_tokens_seen[2] == 512   # conversation

    def test_timing_recorded(self):
        """Each successful inference should have timing recorded."""
        out = {"status": "complete", "tool": "timer", "params": {}}
        examples = [make_tool_example("timer", out)] * 3

        def slow_fn(system_prompt, user_input, max_tokens):
            return json.dumps(out)

        results = evaluate.run_evaluation(examples, slow_fn, MagicMock())
        assert len(results["timings"]) == 3
        assert all(t >= 0 for t in results["timings"])

    def test_malformed_messages_skipped(self):
        """Examples with < 3 messages should be logged as errors."""
        bad_example = {"messages": [{"role": "system", "content": "sys"}]}
        good_out = {"status": "complete", "tool": "timer", "params": {}}
        good_example = make_tool_example("timer", good_out)

        def infer_fn(system_prompt, user_input, max_tokens):
            return json.dumps(good_out)

        results = evaluate.run_evaluation(
            [bad_example, good_example], infer_fn, MagicMock()
        )
        assert len(results["errors"]) == 1
        assert "malformed" in results["errors"][0]["user_input"]
        assert results["json_valid"] == 1

    def test_schema_exact_tracked(self):
        """schema_exact should count examples with no extra keys."""
        # Exact keys: matches expected exactly
        out = {"status": "complete", "tool": "timer", "params": {"duration": "10m"}}
        examples = [make_tool_example("timer", out)]
        infer_fn = self._make_infer_fn([json.dumps(out)])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["schema_exact"] == 1

    def test_schema_exact_fails_with_extra_keys(self):
        """Extra keys in actual output should not count as schema_exact."""
        expected = {"status": "complete", "tool": "timer", "params": {}}
        actual = {"status": "complete", "tool": "timer", "params": {}, "extra": True}
        examples = [make_tool_example("timer", expected)]
        infer_fn = self._make_infer_fn([json.dumps(actual)])

        results = evaluate.run_evaluation(examples, infer_fn, MagicMock())
        assert results["schema_match"] == 1  # required keys present
        assert results["schema_exact"] == 0  # has extra key


# ============================================================
# Tests for print_results
# ============================================================

class TestPrintResults:
    """Test the results printer (just verify no crashes)."""

    def test_print_empty(self, capsys):
        results = {"total": 0, "json_valid": 0, "schema_match": 0,
                   "exact_match": 0, "by_category": {}, "errors": [], "timings": []}
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "No examples evaluated" in captured.out

    def test_print_with_data(self, capsys):
        results = {
            "total": 10, "json_valid": 8, "schema_match": 7,
            "exact_match": 5, "errors": [],
            "timings": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
            "by_category": {
                "tool_calls": {
                    "total": 5, "json_valid": 4, "schema_match": 4, "exact_match": 3,
                    "field_results": {"status": [True, True, True, False, True]},
                },
                "conversation": {
                    "total": 5, "json_valid": 4, "schema_match": 3, "exact_match": 2,
                    "field_results": {"has_say": [True, True, True, True]},
                },
            },
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "EVALUATION RESULTS" in captured.out
        assert "80.0%" in captured.out  # json_valid rate
        assert "tool_calls" in captured.out
        assert "conversation" in captured.out

    def test_print_pass_threshold(self, capsys):
        """>=95% JSON valid and >=90% schema and >=40% exact = PASS."""
        results = {
            "total": 100, "json_valid": 96, "schema_match": 91,
            "schema_exact": 80,
            "exact_match": 50, "errors": [], "timings": [0.5] * 100,
            "by_category": {},
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "PASS" in captured.out

    def test_print_marginal_threshold(self, capsys):
        """80-94% JSON valid or low exact_match = MARGINAL."""
        results = {
            "total": 100, "json_valid": 85, "schema_match": 75,
            "schema_exact": 60,
            "exact_match": 30, "errors": [], "timings": [0.5] * 100,
            "by_category": {},
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "MARGINAL" in captured.out

    def test_print_fail_threshold(self, capsys):
        """<80% JSON valid = FAIL."""
        results = {
            "total": 100, "json_valid": 60, "schema_match": 40,
            "schema_exact": 20,
            "exact_match": 10, "errors": [], "timings": [0.5] * 100,
            "by_category": {},
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "FAIL" in captured.out

    def test_print_high_json_low_exact_marginal(self, capsys):
        """High JSON/schema but low exact_match should be MARGINAL not PASS."""
        results = {
            "total": 100, "json_valid": 98, "schema_match": 95,
            "schema_exact": 90,
            "exact_match": 20,  # below 40% threshold
            "errors": [], "timings": [0.5] * 100,
            "by_category": {},
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "MARGINAL" in captured.out

    def test_print_with_errors(self, capsys):
        results = {
            "total": 5, "json_valid": 3, "schema_match": 2,
            "exact_match": 1, "timings": [0.5] * 3,
            "errors": [{"index": 0, "category": "tool_calls", "error": "timeout"}],
            "by_category": {},
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "Errors: 1" in captured.out

    def test_print_field_accuracy_float(self, capsys):
        """Float field values (like params_values) should print with %."""
        results = {
            "total": 5, "json_valid": 5, "schema_match": 5,
            "exact_match": 3, "errors": [], "timings": [0.5] * 5,
            "by_category": {
                "tool_calls": {
                    "total": 5, "json_valid": 5, "schema_match": 5, "exact_match": 3,
                    "field_results": {"params_values": [1.0, 0.5, 0.75, 1.0, 0.0]},
                },
            },
        }
        evaluate.print_results(results)
        captured = capsys.readouterr()
        assert "params_values" in captured.out


# ============================================================
# Tests for save_results
# ============================================================

class TestSaveResults:
    """Test saving evaluation results to JSON."""

    def test_save_basic(self, tmp_path):
        output = tmp_path / "results.json"
        results = {
            "total": 10, "json_valid": 8, "schema_match": 7,
            "exact_match": 5, "errors": [], "timings": [0.5] * 10,
            "by_category": defaultdict(lambda: {
                "total": 0, "json_valid": 0, "schema_match": 0,
                "exact_match": 0, "field_results": defaultdict(list),
            }),
        }
        results["by_category"]["tool_calls"]["total"] = 5
        results["by_category"]["tool_calls"]["json_valid"] = 4
        results["by_category"]["tool_calls"]["schema_match"] = 4
        results["by_category"]["tool_calls"]["exact_match"] = 3
        results["by_category"]["tool_calls"]["field_results"]["status"] = [True, True, False, True, True]

        evaluate.save_results(results, output)
        assert output.exists()

        saved = json.loads(output.read_text())
        assert saved["total"] == 10
        assert saved["json_valid_pct"] == 80.0
        assert "tool_calls" in saved["by_category"]
        assert saved["avg_time_s"] == 0.5

    def test_save_creates_parent_dirs(self, tmp_path):
        output = tmp_path / "sub" / "dir" / "results.json"
        results = {
            "total": 1, "json_valid": 1, "schema_match": 1,
            "exact_match": 1, "errors": [], "timings": [0.1],
            "by_category": {},
        }
        evaluate.save_results(results, output)
        assert output.exists()

    def test_save_no_timings(self, tmp_path):
        """Should not include timing stats when no timings."""
        output = tmp_path / "results.json"
        results = {
            "total": 0, "json_valid": 0, "schema_match": 0,
            "exact_match": 0, "errors": [], "timings": [],
            "by_category": {},
        }
        evaluate.save_results(results, output)
        saved = json.loads(output.read_text())
        assert "avg_time_s" not in saved

    def test_save_with_zero_total(self, tmp_path):
        """Should handle division by zero gracefully."""
        output = tmp_path / "results.json"
        results = {
            "total": 0, "json_valid": 0, "schema_match": 0,
            "exact_match": 0, "errors": [], "timings": [],
            "by_category": {},
        }
        evaluate.save_results(results, output)
        saved = json.loads(output.read_text())
        assert saved["json_valid_pct"] == 0


# ============================================================
# Tests for config loading
# ============================================================

class TestEvaluateConfigLoading:
    """Test LoRA config loading for evaluation."""

    def test_config_loads(self):
        config = evaluate.load_lora_config()
        assert isinstance(config, dict)
        assert "model" in config

    def test_config_has_adapter_path(self):
        config = evaluate.load_lora_config()
        assert "adapter_path" in config


# ============================================================
# Tests for infer_ollama
# ============================================================

class TestInferOllama:
    """Test the Ollama inference backend.

    Note: requests is imported locally inside infer_ollama, so we must
    patch 'requests.post' directly (the global module), not 'evaluate.requests'.
    """

    @patch("requests.post")
    def test_ollama_success(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"response": '{"status": "complete"}'}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = evaluate.infer_ollama("ora", "system prompt", "user input", 200)
        assert result == '{"status": "complete"}'

        # Verify Ora's exact prompt format
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        assert payload["prompt"] == "system prompt\n\n[USER]\nuser input"
        assert payload["format"] == "json"
        assert payload["options"]["temperature"] == 0.0

    @patch("requests.post")
    def test_ollama_error(self, mock_post):
        mock_post.side_effect = Exception("connection refused")
        result = evaluate.infer_ollama("ora", "sys", "input", 200)
        assert "ERROR:" in result

    @patch("requests.post")
    def test_ollama_empty_response(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {}  # no "response" key
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = evaluate.infer_ollama("ora", "sys", "input", 200)
        assert result == ""


# ============================================================
# Tests for infer_mlx
# ============================================================

class TestInferMlx:
    """Test the MLX inference backend with mocks.

    Since infer_mlx does `from mlx_lm import load, generate` locally,
    we mock the mlx_lm module itself.
    """

    def setup_method(self):
        """Clear the model cache between tests."""
        if hasattr(evaluate.infer_mlx, "_cache"):
            evaluate.infer_mlx._cache.clear()

    def _setup_mlx_mock(self):
        """Create and install a mock mlx_lm module with sample_utils."""
        mock_mlx = MagicMock()
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "formatted prompt"
        mock_mlx.load.return_value = (mock_model, mock_tokenizer)
        mock_mlx.generate.return_value = '  {"status": "complete"}  '

        # Mock the sample_utils submodule (make_sampler returns a callable)
        mock_sample_utils = MagicMock()
        mock_sample_utils.make_sampler.return_value = lambda x: x
        mock_mlx.sample_utils = mock_sample_utils

        return mock_mlx, mock_sample_utils

    def test_mlx_inference_calls(self):
        """Should call load() then generate() with correct args."""
        mock_mlx, mock_sample_utils = self._setup_mlx_mock()
        with patch.dict("sys.modules", {
            "mlx_lm": mock_mlx,
            "mlx_lm.sample_utils": mock_sample_utils,
        }):
            result = evaluate.infer_mlx(
                "test-model", "adapter-path", "system", "user input", 200
            )

        mock_mlx.load.assert_called_once_with(
            "test-model", adapter_path="adapter-path"
        )
        assert result == '{"status": "complete"}'

    def test_mlx_no_adapter(self):
        """No adapter should pass adapter_path=None to load()."""
        mock_mlx, mock_sample_utils = self._setup_mlx_mock()
        with patch.dict("sys.modules", {
            "mlx_lm": mock_mlx,
            "mlx_lm.sample_utils": mock_sample_utils,
        }):
            evaluate.infer_mlx("test-model", None, "system", "input", 200)

        mock_mlx.load.assert_called_once_with("test-model", adapter_path=None)

    def test_mlx_caching(self):
        """Second call with same model+adapter should reuse cached model."""
        mock_mlx, mock_sample_utils = self._setup_mlx_mock()
        with patch.dict("sys.modules", {
            "mlx_lm": mock_mlx,
            "mlx_lm.sample_utils": mock_sample_utils,
        }):
            evaluate.infer_mlx("model", "adapter", "sys", "input1", 200)
            evaluate.infer_mlx("model", "adapter", "sys", "input2", 200)

        # load should only be called once (cached on second call)
        mock_mlx.load.assert_called_once()
        assert mock_mlx.generate.call_count == 2


# ============================================================
# Tests for main() CLI parsing
# ============================================================

class TestMainCLI:
    """Test CLI argument handling in main()."""

    def test_dry_run(self, tmp_path, capsys):
        """Dry run should print config and exit without inference."""
        # Create a minimal val file
        val_file = tmp_path / "valid.jsonl"
        out = {"status": "complete", "tool": "timer", "params": {}}
        examples = [make_tool_example("timer", out)] * 3
        val_file.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        with patch("sys.argv", ["evaluate.py", "--dry-run", "--val-file", str(val_file)]):
            evaluate.main()

        captured = capsys.readouterr()
        assert "DRY RUN" in captured.out
        assert "Val examples:   3" in captured.out

    def test_missing_val_file(self, tmp_path):
        """Should exit with error if val file doesn't exist."""
        with patch("sys.argv", ["evaluate.py", "--val-file", str(tmp_path / "nope.jsonl")]):
            with pytest.raises(SystemExit) as exc_info:
                evaluate.main()
            assert exc_info.value.code == 1

    def test_no_adapter_flag(self, tmp_path, capsys):
        """--no-adapter should set adapter_path to None in dry run."""
        val_file = tmp_path / "valid.jsonl"
        out = {"status": "complete", "tool": "timer", "params": {}}
        val_file.write_text(json.dumps(make_tool_example("timer", out)) + "\n")

        with patch("sys.argv", ["evaluate.py", "--dry-run", "--no-adapter",
                                "--val-file", str(val_file)]):
            evaluate.main()

        captured = capsys.readouterr()
        assert "(none" in captured.out  # "(none — baseline)"

    def test_limit_flag(self, tmp_path, capsys):
        """--limit should restrict examples loaded."""
        val_file = tmp_path / "valid.jsonl"
        out = {"status": "complete", "tool": "timer", "params": {}}
        examples = [make_tool_example(f"input_{i}", out) for i in range(20)]
        val_file.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        with patch("sys.argv", ["evaluate.py", "--dry-run", "--limit", "5",
                                "--val-file", str(val_file)]):
            evaluate.main()

        captured = capsys.readouterr()
        assert "Val examples:   5" in captured.out

    def test_mlx_mode_missing_adapter(self, tmp_path):
        """MLX mode without adapter (and not --no-adapter) should error."""
        val_file = tmp_path / "valid.jsonl"
        out = {"status": "complete", "tool": "timer", "params": {}}
        val_file.write_text(json.dumps(make_tool_example("timer", out)) + "\n")

        # Set adapter path to nonexistent location
        with patch("sys.argv", ["evaluate.py", "--mode", "mlx",
                                "--adapter-path", str(tmp_path / "no_adapter"),
                                "--val-file", str(val_file)]):
            with pytest.raises(SystemExit) as exc_info:
                evaluate.main()
            assert exc_info.value.code == 1

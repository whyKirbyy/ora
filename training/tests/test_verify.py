"""Tests for verify.py — structural, schema, and semantic validation rules.

Tests are organized by output type (tool_call, device_command, conversation)
and verify that:
  - Valid examples pass verification
  - Invalid examples fail with the correct error field
  - Edge cases and boundary values are handled
"""

import json
import copy
import tempfile
from pathlib import Path

import pytest

from verify import TrainingDataVerifier, ValidationResult, ValidationError, load_config


@pytest.fixture
def verifier(config):
    """Create a TrainingDataVerifier from the real config."""
    return TrainingDataVerifier(config)


# ============================================================
# Helper to build examples quickly
# ============================================================

def make_tool(status="complete", tool="calculator", params=None,
              missing=None, question=None, speak=None, options=None,
              category="tool_calls"):
    output = {"status": status, "tool": tool, "params": params or {}}
    if missing is not None:
        output["missing"] = missing
    if question is not None:
        output["question"] = question
    if speak is not None:
        output["speak"] = speak
    if options is not None:
        output["options"] = options
    return {
        "user_input": "test input",
        "category": category,
        "expected_output": output,
    }


def make_device(status="complete", actions=None, missing=None, question=None,
                category="device_commands"):
    output = {"status": status, "actions": actions or []}
    if missing is not None:
        output["missing"] = missing
    if question is not None:
        output["question"] = question
    return {
        "user_input": "test device input",
        "category": category,
        "expected_output": output,
    }


def make_conversation(say="Hello", question=None, continue_conv=False,
                      cancelled=False, category="conversation"):
    return {
        "user_input": "test convo input",
        "category": category,
        "expected_output": {
            "say": say,
            "question": question,
            "continue_conversation": continue_conv,
            "cancelled": cancelled,
        },
    }


# ============================================================
# Structural checks
# ============================================================

class TestStructuralValidation:

    def test_empty_user_input_fails(self, verifier):
        ex = make_tool()
        ex["user_input"] = ""
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("user_input" in e.field for e in result.errors)

    def test_non_dict_output_fails(self, verifier):
        ex = {"user_input": "hello", "category": "tool_call", "expected_output": "bad"}
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("expected_output" in e.field for e in result.errors)

    def test_empty_output_fails(self, verifier):
        ex = {"user_input": "hello", "category": "tool_call", "expected_output": {}}
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_unknown_category_warns(self, verifier):
        ex = make_tool(category="unknown_category")
        # Remove tool key so it doesn't route to tool_call
        del ex["expected_output"]["tool"]
        del ex["expected_output"]["params"]
        ex["expected_output"]["status"] = "complete"
        result = verifier.verify_example(ex, 1)
        assert len(result.warnings) > 0
        assert any("category" in w.field for w in result.warnings)


# ============================================================
# Tool call validation
# ============================================================

class TestToolCallValidation:

    def test_valid_calculator_passes(self, verifier, valid_tool_calculator):
        result = verifier.verify_example(valid_tool_calculator, 1)
        assert result.valid, f"Expected valid, got errors: {result.errors}"

    def test_valid_timer_passes(self, verifier, valid_tool_timer):
        result = verifier.verify_example(valid_tool_timer, 1)
        assert result.valid

    def test_valid_alarm_passes(self, verifier, valid_tool_alarm):
        result = verifier.verify_example(valid_tool_alarm, 1)
        assert result.valid

    def test_valid_converter_passes(self, verifier, valid_tool_converter):
        result = verifier.verify_example(valid_tool_converter, 1)
        assert result.valid

    def test_valid_needs_info_passes(self, verifier, valid_tool_needs_info):
        result = verifier.verify_example(valid_tool_needs_info, 1)
        assert result.valid

    def test_valid_needs_confirmation_passes(self, verifier, valid_tool_needs_confirmation):
        result = verifier.verify_example(valid_tool_needs_confirmation, 1)
        assert result.valid

    def test_valid_error_passes(self, verifier, valid_tool_error):
        result = verifier.verify_example(valid_tool_error, 1)
        assert result.valid

    # --- Invalid cases ---

    def test_missing_status_fails(self, verifier):
        ex = make_tool()
        del ex["expected_output"]["status"]
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("status" in e.field for e in result.errors)

    def test_invalid_status_fails(self, verifier):
        ex = make_tool(status="pending")
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("status" in e.field for e in result.errors)

    def test_invalid_tool_name_fails(self, verifier):
        ex = make_tool(tool="weather")
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("tool" in e.field for e in result.errors)

    def test_missing_tool_name_fails(self, verifier):
        ex = make_tool(tool=None, status="complete")
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("tool" in e.field for e in result.errors)

    def test_error_status_with_null_tool_passes(self, verifier):
        ex = make_tool(status="error", tool=None, speak="Not available")
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_error_status_with_invalid_tool_fails(self, verifier):
        ex = make_tool(status="error", tool="fake_tool")
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_params_not_dict_fails(self, verifier):
        ex = make_tool()
        ex["expected_output"]["params"] = "not a dict"
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("params" in e.field for e in result.errors)

    # --- Required params ---

    def test_calculator_missing_expression_fails(self, verifier):
        ex = make_tool(tool="calculator", params={})
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("params" in e.field for e in result.errors)

    def test_timer_missing_duration_fails(self, verifier):
        ex = make_tool(tool="timer", params={})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_alarm_missing_time_fails(self, verifier):
        ex = make_tool(tool="alarm", params={})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_converter_missing_params_fails(self, verifier):
        ex = make_tool(tool="unit_converter", params={"value": 10})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_converter_all_params_passes(self, verifier):
        ex = make_tool(
            tool="unit_converter",
            params={"value": 10, "from_unit": "km", "to_unit": "miles"},
        )
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_list_timers_no_params_passes(self, verifier):
        ex = make_tool(tool="list_timers", params={})
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_cancel_scheduled_requires_target_type(self, verifier):
        ex = make_tool(tool="cancel_scheduled", params={})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_cancel_scheduled_invalid_target_type_fails(self, verifier):
        ex = make_tool(tool="cancel_scheduled", params={"target_type": "reminder"})
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("target_type" in e.field for e in result.errors)

    def test_cancel_scheduled_valid_target_passes(self, verifier):
        ex = make_tool(tool="cancel_scheduled", params={"target_type": "timer"})
        result = verifier.verify_example(ex, 1)
        assert result.valid

    # --- Tool-specific validations ---

    def test_calculator_empty_expression_fails(self, verifier):
        ex = make_tool(tool="calculator", params={"expression": ""})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_calculator_non_string_expression_fails(self, verifier):
        ex = make_tool(tool="calculator", params={"expression": 42})
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_timer_non_string_duration_warns(self, verifier):
        ex = make_tool(tool="timer", params={"duration": 300})
        result = verifier.verify_example(ex, 1)
        # This should be a warning, not an error
        assert len(result.warnings) > 0

    def test_converter_non_numeric_value_fails(self, verifier):
        ex = make_tool(
            tool="unit_converter",
            params={"value": "ten", "from_unit": "km", "to_unit": "miles"},
        )
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("value" in e.field for e in result.errors)

    # --- needs_info / needs_confirmation ---

    def test_needs_info_without_question_warns(self, verifier):
        ex = make_tool(status="needs_info", tool="timer", params={})
        result = verifier.verify_example(ex, 1)
        # Should warn but still be valid (warning, not error)
        assert len(result.warnings) > 0

    def test_needs_confirmation_without_options_warns(self, verifier):
        ex = make_tool(status="needs_confirmation", tool="alarm", params={})
        result = verifier.verify_example(ex, 1)
        assert len(result.warnings) > 0


# ============================================================
# Device command validation
# ============================================================

class TestDeviceCommandValidation:

    def test_valid_single_device_passes(self, verifier, valid_device_single):
        result = verifier.verify_example(valid_device_single, 1)
        assert result.valid, f"Errors: {result.errors}"

    def test_valid_multi_device_passes(self, verifier, valid_device_multi):
        result = verifier.verify_example(valid_device_multi, 1)
        assert result.valid

    def test_valid_needs_info_passes(self, verifier, valid_device_needs_info):
        result = verifier.verify_example(valid_device_needs_info, 1)
        assert result.valid

    def test_valid_cancelled_passes(self, verifier, valid_device_cancelled):
        result = verifier.verify_example(valid_device_cancelled, 1)
        assert result.valid

    # --- Invalid cases ---

    def test_missing_status_fails(self, verifier):
        ex = make_device(actions=[{"device": "tv", "property": "power", "value": "on"}])
        del ex["expected_output"]["status"]
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_invalid_status_fails(self, verifier):
        ex = make_device(
            status="pending",
            actions=[{"device": "tv", "property": "power", "value": "on"}],
        )
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_empty_actions_fails(self, verifier):
        ex = make_device(status="complete", actions=[])
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("actions" in e.field for e in result.errors)

    def test_actions_not_list_fails(self, verifier):
        ex = make_device()
        ex["expected_output"]["actions"] = "not a list"
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_action_not_dict_fails(self, verifier):
        ex = make_device(actions=["not a dict"])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    # --- Device validation ---

    def test_unknown_device_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "microwave", "property": "power", "value": "on"}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("device" in e.field for e in result.errors)

    def test_missing_device_fails(self, verifier):
        ex = make_device(actions=[
            {"property": "power", "value": "on"}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_all_lights_device_passes(self, verifier):
        """'all_lights' is a special aggregate device that should be accepted."""
        ex = make_device(actions=[
            {"device": "all_lights", "property": "power", "value": "off"}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    # --- Property validation ---

    def test_invalid_property_for_device_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "front_door_lock", "property": "brightness", "value": 50}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("property" in e.field for e in result.errors)

    def test_valid_property_for_device_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "front_door_lock", "property": "state", "value": "lock"}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    # --- Value validation ---

    def test_invalid_enum_value_fails(self, verifier):
        """power must be 'on' or 'off', not 'toggle'."""
        ex = make_device(actions=[
            {"device": "tv", "property": "power", "value": "toggle"}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("value" in e.field for e in result.errors)

    def test_valid_enum_value_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "tv", "property": "power", "value": "on"}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_brightness_in_range_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_lights", "property": "brightness", "value": 50}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_brightness_out_of_range_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_lights", "property": "brightness", "value": 200}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_brightness_zero_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_lights", "property": "brightness", "value": 0}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_brightness_100_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_lights", "property": "brightness", "value": 100}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_temperature_out_of_range_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "thermostat", "property": "temperature", "value": 50}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_temperature_min_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "thermostat", "property": "temperature", "value": 16}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_temperature_max_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "thermostat", "property": "temperature", "value": 30}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_fan_speed_in_range_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_fan", "property": "speed", "value": 3}
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_fan_speed_out_of_range_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "living_room_fan", "property": "speed", "value": 10}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_lock_state_valid_values(self, verifier):
        for value in ["lock", "unlock", "open", "close"]:
            ex = make_device(actions=[
                {"device": "front_door_lock", "property": "state", "value": value}
            ])
            result = verifier.verify_example(ex, 1)
            assert result.valid, f"State '{value}' should be valid"

    def test_volume_range(self, verifier):
        for value in [0, 50, 100]:
            ex = make_device(actions=[
                {"device": "speakers", "property": "volume", "value": value}
            ])
            result = verifier.verify_example(ex, 1)
            assert result.valid, f"Volume {value} should be valid"

    def test_volume_out_of_range(self, verifier):
        ex = make_device(actions=[
            {"device": "speakers", "property": "volume", "value": 150}
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    # --- Consistency checks ---

    def test_null_value_with_complete_status_fails(self, verifier):
        """If a value is null, status should be needs_info, not complete."""
        ex = make_device(
            status="complete",
            actions=[{"device": "thermostat", "property": "temperature", "value": None}],
        )
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("status" in e.field for e in result.errors)

    def test_null_value_with_needs_info_passes(self, verifier):
        ex = make_device(
            status="needs_info",
            actions=[{"device": "thermostat", "property": "temperature", "value": None}],
            missing="actions[0].value",
            question="What temperature?",
        )
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_needs_info_without_question_warns(self, verifier):
        ex = make_device(
            status="needs_info",
            actions=[{"device": "thermostat", "property": "temperature", "value": None}],
        )
        result = verifier.verify_example(ex, 1)
        # Should produce warnings but still be valid (warnings, not errors)
        assert len(result.warnings) > 0

    # --- Multi-device ---

    def test_multi_action_all_valid_passes(self, verifier):
        ex = make_device(actions=[
            {"device": "bedroom_lights", "property": "power", "value": "on"},
            {"device": "tv", "property": "power", "value": "on"},
            {"device": "living_room_fan", "property": "speed", "value": 3},
        ])
        result = verifier.verify_example(ex, 1)
        assert result.valid

    def test_multi_action_one_invalid_fails(self, verifier):
        ex = make_device(actions=[
            {"device": "bedroom_lights", "property": "power", "value": "on"},
            {"device": "fake_device", "property": "power", "value": "on"},
        ])
        result = verifier.verify_example(ex, 1)
        assert not result.valid


# ============================================================
# Conversation validation
# ============================================================

class TestConversationValidation:

    def test_valid_simple_passes(self, verifier, valid_conversation_simple):
        result = verifier.verify_example(valid_conversation_simple, 1)
        assert result.valid

    def test_valid_continue_passes(self, verifier, valid_conversation_continue):
        result = verifier.verify_example(valid_conversation_continue, 1)
        assert result.valid

    def test_valid_cancelled_passes(self, verifier, valid_conversation_cancelled):
        result = verifier.verify_example(valid_conversation_cancelled, 1)
        assert result.valid

    # --- Invalid cases ---

    def test_missing_say_fails(self, verifier):
        ex = make_conversation()
        del ex["expected_output"]["say"]
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("say" in e.field for e in result.errors)

    def test_say_not_string_fails(self, verifier):
        ex = make_conversation()
        ex["expected_output"]["say"] = 42
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_missing_continue_conversation_fails(self, verifier):
        ex = make_conversation()
        del ex["expected_output"]["continue_conversation"]
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_continue_conversation_not_bool_fails(self, verifier):
        ex = make_conversation()
        ex["expected_output"]["continue_conversation"] = "yes"
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_missing_cancelled_fails(self, verifier):
        ex = make_conversation()
        del ex["expected_output"]["cancelled"]
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_cancelled_not_bool_fails(self, verifier):
        ex = make_conversation()
        ex["expected_output"]["cancelled"] = 0
        result = verifier.verify_example(ex, 1)
        assert not result.valid

    def test_question_non_string_fails(self, verifier):
        ex = make_conversation()
        ex["expected_output"]["question"] = 42
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("question" in e.field for e in result.errors)

    def test_question_null_passes(self, verifier):
        ex = make_conversation(question=None)
        result = verifier.verify_example(ex, 1)
        assert result.valid

    # --- Consistency ---

    def test_cancelled_and_continue_contradicts(self, verifier):
        ex = make_conversation(continue_conv=True, cancelled=True)
        result = verifier.verify_example(ex, 1)
        assert not result.valid
        assert any("flags" in e.field for e in result.errors)

    def test_cancelled_with_long_say_warns(self, verifier):
        ex = make_conversation(
            say="This is a very long response that should not be present when cancelled " * 2,
            cancelled=True,
            continue_conv=False,
        )
        result = verifier.verify_example(ex, 1)
        assert len(result.warnings) > 0


# ============================================================
# Seed file cross-validation
# ============================================================

class TestSeedFileVerification:
    """Run the verifier against all real seed examples — they should all pass."""

    def _load_seeds(self, path: Path) -> list:
        examples = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
        return examples

    def test_all_tool_call_seeds_pass(self, verifier, seeds_dir):
        seeds = self._load_seeds(seeds_dir / "tool_calls.jsonl")
        for i, seed in enumerate(seeds, 1):
            result = verifier.verify_example(seed, i)
            assert result.valid, (
                f"Seed tool_calls.jsonl line {i} failed: "
                f"{[str(e) for e in result.errors]}"
            )

    def test_all_device_command_seeds_pass(self, verifier, seeds_dir):
        seeds = self._load_seeds(seeds_dir / "device_commands.jsonl")
        for i, seed in enumerate(seeds, 1):
            result = verifier.verify_example(seed, i)
            assert result.valid, (
                f"Seed device_commands.jsonl line {i} failed: "
                f"{[str(e) for e in result.errors]}"
            )

    def test_all_conversation_seeds_pass(self, verifier, seeds_dir):
        seeds = self._load_seeds(seeds_dir / "conversation.jsonl")
        for i, seed in enumerate(seeds, 1):
            result = verifier.verify_example(seed, i)
            assert result.valid, (
                f"Seed conversation.jsonl line {i} failed: "
                f"{[str(e) for e in result.errors]}"
            )

    def test_all_edge_case_seeds_pass(self, verifier, seeds_dir):
        seeds = self._load_seeds(seeds_dir / "edge_cases.jsonl")
        for i, seed in enumerate(seeds, 1):
            result = verifier.verify_example(seed, i)
            assert result.valid, (
                f"Seed edge_cases.jsonl line {i} failed: "
                f"{[str(e) for e in result.errors]}"
            )


# ============================================================
# ValidationResult / ValidationError dataclasses
# ============================================================

class TestValidationDataclasses:

    def test_validation_error_str(self):
        err = ValidationError(field="tool", message="Invalid tool", severity="error")
        s = str(err)
        assert "ERROR" in s
        assert "tool" in s
        assert "Invalid tool" in s

    def test_validation_error_warning_str(self):
        err = ValidationError(field="x", message="minor issue", severity="warning")
        assert "WARNING" in str(err)

    def test_validation_result_pass_str(self):
        r = ValidationResult(line_number=5, user_input="test input", valid=True)
        s = str(r)
        assert "PASS" in s
        assert "5" in s

    def test_validation_result_fail_str(self):
        r = ValidationResult(
            line_number=3,
            user_input="bad input",
            valid=False,
            errors=[ValidationError("tool", "bad tool")],
        )
        s = str(r)
        assert "FAIL" in s
        assert "bad tool" in s

"""Tests for generate.py — prompt building, response parsing, batch numbering.

These tests do NOT call the real GLM-4.7 API. They test all the logic
around prompt construction, JSONL parsing, batch file management, and
seed loading.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from generate import (
    load_config,
    load_seeds,
    format_seeds_for_prompt,
    build_generation_prompt,
    parse_response_to_examples,
    save_batch,
    get_next_batch_number,
    TRAINING_DIR,
)


# ============================================================
# Seed loading
# ============================================================

class TestLoadSeeds:

    def test_load_tool_call_seeds(self):
        seeds = load_seeds("tool_calls")
        assert len(seeds) > 0
        for seed in seeds:
            assert "user_input" in seed
            assert "expected_output" in seed

    def test_load_device_command_seeds(self):
        seeds = load_seeds("device_commands")
        assert len(seeds) > 0

    def test_load_conversation_seeds(self):
        seeds = load_seeds("conversation")
        assert len(seeds) > 0

    def test_load_edge_case_seeds(self):
        seeds = load_seeds("edge_cases")
        assert len(seeds) > 0

    def test_nonexistent_category_exits(self):
        with pytest.raises(SystemExit):
            load_seeds("nonexistent_category")


# ============================================================
# Prompt formatting
# ============================================================

class TestFormatSeedsForPrompt:

    def test_formats_seeds_as_text(self):
        seeds = [
            {
                "user_input": "What's 2+2",
                "expected_output": {"status": "complete", "tool": "calculator"},
            },
            {
                "user_input": "Set a timer",
                "expected_output": {"status": "needs_info", "tool": "timer"},
            },
        ]
        result = format_seeds_for_prompt(seeds, count=2)
        assert 'User: "What\'s 2+2"' in result
        assert 'User: "Set a timer"' in result
        assert "Output:" in result

    def test_respects_count_limit(self):
        seeds = [{"user_input": f"input_{i}", "expected_output": {}} for i in range(20)]
        result = format_seeds_for_prompt(seeds, count=3)
        assert result.count("User:") == 3

    def test_handles_empty_seeds(self):
        result = format_seeds_for_prompt([], count=5)
        assert result == ""


# ============================================================
# Prompt building
# ============================================================

class TestBuildGenerationPrompt:

    @pytest.fixture
    def config(self):
        return load_config()

    @pytest.fixture
    def tool_seeds(self):
        return load_seeds("tool_calls")

    @pytest.fixture
    def device_seeds(self):
        return load_seeds("device_commands")

    @pytest.fixture
    def convo_seeds(self):
        return load_seeds("conversation")

    @pytest.fixture
    def edge_seeds(self):
        return load_seeds("edge_cases")

    def test_tool_calls_prompt_structure(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        assert "system" in prompt
        assert "user" in prompt
        assert isinstance(prompt["system"], str)
        assert isinstance(prompt["user"], str)

    def test_tool_calls_system_has_tool_names(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        system = prompt["system"]
        assert "calculator" in system
        assert "timer" in system
        assert "alarm" in system
        assert "unit_converter" in system

    def test_tool_calls_system_has_statuses(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        system = prompt["system"]
        assert "complete" in system
        assert "needs_info" in system
        assert "needs_confirmation" in system
        assert "error" in system

    def test_tool_calls_user_has_batch_size(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 25, config)
        assert "25" in prompt["user"]

    def test_tool_calls_user_has_seed_examples(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        # Should contain at least one seed user_input
        assert tool_seeds[0]["user_input"] in prompt["user"]

    def test_device_commands_prompt_has_devices(self, config, device_seeds):
        prompt = build_generation_prompt("device_commands", device_seeds, 20, config)
        system = prompt["system"]
        assert "living_room_lights" in system
        assert "thermostat" in system
        assert "front_door_lock" in system

    def test_device_commands_prompt_has_properties(self, config, device_seeds):
        prompt = build_generation_prompt("device_commands", device_seeds, 20, config)
        system = prompt["system"]
        assert "brightness" in system
        assert "temperature" in system
        assert "volume" in system

    def test_conversation_prompt_structure(self, config, convo_seeds):
        prompt = build_generation_prompt("conversation", convo_seeds, 20, config)
        system = prompt["system"]
        assert "say" in system
        assert "continue_conversation" in system
        assert "cancelled" in system

    def test_edge_cases_prompt_structure(self, config, edge_seeds):
        prompt = build_generation_prompt("edge_cases", edge_seeds, 20, config)
        assert "system" in prompt
        assert "user" in prompt
        assert "edge case" in prompt["system"].lower()

    def test_unknown_category_exits(self, config, tool_seeds):
        with pytest.raises(SystemExit):
            build_generation_prompt("nonexistent", tool_seeds, 20, config)

    def test_prompt_requests_jsonl_format(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        assert "JSONL" in prompt["system"] or "JSON" in prompt["system"]

    def test_prompt_requests_no_markdown(self, config, tool_seeds):
        prompt = build_generation_prompt("tool_calls", tool_seeds, 20, config)
        combined = prompt["system"] + prompt["user"]
        assert "no markdown" in combined.lower() or "nothing else" in combined.lower()


# ============================================================
# Response parsing
# ============================================================

class TestParseResponseToExamples:

    def test_parses_clean_jsonl(self):
        response = (
            '{"user_input": "hello", "expected_output": {"say": "hi"}}\n'
            '{"user_input": "bye", "expected_output": {"say": "goodbye"}}\n'
        )
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 2
        assert examples[0]["user_input"] == "hello"
        assert examples[1]["user_input"] == "bye"

    def test_adds_category_and_generated_flag(self):
        response = '{"user_input": "test", "expected_output": {"say": "ok"}}\n'
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 1
        assert examples[0]["category"] == "conversation"
        assert examples[0]["generated"] is True

    def test_strips_markdown_code_blocks(self):
        response = (
            "```json\n"
            '{"user_input": "test", "expected_output": {"say": "ok"}}\n'
            "```"
        )
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 1

    def test_strips_markdown_code_blocks_no_lang(self):
        response = (
            "```\n"
            '{"user_input": "test", "expected_output": {"say": "ok"}}\n'
            "```"
        )
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 1

    def test_skips_blank_lines(self):
        response = (
            '{"user_input": "a", "expected_output": {"say": "1"}}\n'
            "\n"
            "\n"
            '{"user_input": "b", "expected_output": {"say": "2"}}\n'
        )
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 2

    def test_skips_lines_missing_user_input(self):
        response = '{"expected_output": {"say": "hi"}}\n'
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 0

    def test_skips_lines_missing_expected_output(self):
        response = '{"user_input": "hello"}\n'
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 0

    def test_skips_invalid_json(self):
        response = (
            '{"user_input": "good", "expected_output": {"say": "ok"}}\n'
            "not json at all\n"
            '{"user_input": "also good", "expected_output": {"say": "ok"}}\n'
        )
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 2

    def test_handles_completely_empty_response(self):
        examples = parse_response_to_examples("", "conversation")
        assert len(examples) == 0

    def test_handles_only_whitespace(self):
        examples = parse_response_to_examples("   \n\n  \n", "conversation")
        assert len(examples) == 0

    def test_handles_only_markdown_wrapper(self):
        examples = parse_response_to_examples("```json\n```", "conversation")
        assert len(examples) == 0

    def test_preserves_unicode(self):
        response = '{"user_input": "Quelle est la temp\\u00e9rature", "expected_output": {"say": "ok"}}\n'
        examples = parse_response_to_examples(response, "conversation")
        assert len(examples) == 1
        assert "température" in examples[0]["user_input"]


# ============================================================
# Batch numbering
# ============================================================

class TestBatchNumbering:

    def test_first_batch_is_1_when_empty(self, tmp_path):
        """When generated/ is empty, next batch number should be 1."""
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()
        with patch("generate.TRAINING_DIR", tmp_path):
            num = get_next_batch_number()
        assert num == 1

    def test_increments_from_existing(self, tmp_path):
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()
        (generated_dir / "batch_001.jsonl").write_text("")
        (generated_dir / "batch_002.jsonl").write_text("")
        with patch("generate.TRAINING_DIR", tmp_path):
            num = get_next_batch_number()
        assert num == 3

    def test_handles_gaps(self, tmp_path):
        """If batch_001 and batch_005 exist, next should be 6."""
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()
        (generated_dir / "batch_001.jsonl").write_text("")
        (generated_dir / "batch_005.jsonl").write_text("")
        with patch("generate.TRAINING_DIR", tmp_path):
            num = get_next_batch_number()
        assert num == 6

    def test_ignores_non_batch_files(self, tmp_path):
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()
        (generated_dir / "batch_003.jsonl").write_text("")
        (generated_dir / "generation_log.jsonl").write_text("")
        (generated_dir / "random_file.txt").write_text("")
        with patch("generate.TRAINING_DIR", tmp_path):
            num = get_next_batch_number()
        assert num == 4


# ============================================================
# Batch saving
# ============================================================

class TestSaveBatch:

    def test_saves_jsonl_file(self, tmp_path):
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()

        examples = [
            {"user_input": "a", "expected_output": {"say": "1"}},
            {"user_input": "b", "expected_output": {"say": "2"}},
        ]

        with patch("generate.TRAINING_DIR", tmp_path):
            batch_file = save_batch(examples, 1)

        assert batch_file.exists()
        assert batch_file.name == "batch_001.jsonl"

        lines = batch_file.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["user_input"] == "a"
        assert json.loads(lines[1])["user_input"] == "b"

    def test_batch_number_formatting(self, tmp_path):
        generated_dir = tmp_path / "generated"
        generated_dir.mkdir()

        with patch("generate.TRAINING_DIR", tmp_path):
            f1 = save_batch([{"user_input": "x", "expected_output": {}}], 1)
            f42 = save_batch([{"user_input": "x", "expected_output": {}}], 42)
            f100 = save_batch([{"user_input": "x", "expected_output": {}}], 100)

        assert f1.name == "batch_001.jsonl"
        assert f42.name == "batch_042.jsonl"
        assert f100.name == "batch_100.jsonl"

    def test_creates_generated_dir_if_missing(self, tmp_path):
        with patch("generate.TRAINING_DIR", tmp_path):
            batch_file = save_batch([{"user_input": "x", "expected_output": {}}], 1)
        assert (tmp_path / "generated").is_dir()
        assert batch_file.exists()

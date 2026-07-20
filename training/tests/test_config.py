"""Tests for config.yaml loading, seed files, and path resolution."""

import json
from pathlib import Path

import pytest
import yaml


class TestConfigLoading:
    """Test that config.yaml loads correctly and has all required sections."""

    def test_config_loads(self, config):
        assert config is not None
        assert isinstance(config, dict)

    def test_has_api_section(self, config):
        assert "api" in config
        assert "base_url" in config["api"]
        assert "model" in config["api"]
        assert "requests_per_minute" in config["api"]
        assert "delay_between_requests" in config["api"]

    def test_api_values(self, config):
        assert config["api"]["model"] == "glm-4.7"
        assert "z.ai" in config["api"]["base_url"]
        assert "coding" in config["api"]["base_url"], "Should use coding plan endpoint"
        assert config["api"]["requests_per_minute"] > 0
        assert config["api"]["delay_between_requests"] > 0

    def test_has_generation_section(self, config):
        assert "generation" in config
        assert "batch_size" in config["generation"]
        assert "temperature" in config["generation"]
        assert "max_tokens" in config["generation"]

    def test_generation_values(self, config):
        assert 1 <= config["generation"]["batch_size"] <= 100
        assert 0.0 <= config["generation"]["temperature"] <= 2.0
        assert config["generation"]["max_tokens"] > 0

    def test_has_paths_section(self, config):
        assert "paths" in config
        required_paths = [
            "seeds", "generated", "verified", "rejected", "final",
            "ora_prompts", "ora_devices", "ora_actions",
            "ora_tool_system", "ora_agentic_system", "ora_conversation_system",
        ]
        for key in required_paths:
            assert key in config["paths"], f"Missing path: {key}"

    def test_has_validation_section(self, config):
        assert "validation" in config
        v = config["validation"]
        assert "valid_tools" in v
        assert "valid_actions" in v
        assert "valid_statuses" in v
        assert "valid_devices" in v
        assert "device_properties" in v
        assert "tool_params" in v


class TestPathResolution:
    """Test that all paths in config resolve to real files/dirs."""

    def test_seeds_dir_exists(self, training_dir, config):
        seeds_path = training_dir / config["paths"]["seeds"]
        assert seeds_path.exists(), f"Seeds dir not found: {seeds_path}"
        assert seeds_path.is_dir()

    def test_output_dirs_exist(self, training_dir, config):
        for key in ["generated", "verified", "rejected", "final"]:
            path = training_dir / config["paths"][key]
            assert path.exists(), f"Dir not found: {path}"
            assert path.is_dir()

    def test_ora_prompt_paths_exist(self, training_dir, config):
        """Ora prompt files must exist — they're the ground truth for training."""
        prompt_keys = [
            "ora_tool_system", "ora_agentic_system", "ora_conversation_system",
            "ora_devices", "ora_actions",
        ]
        for key in prompt_keys:
            rel_path = config["paths"][key]
            full_path = training_dir / rel_path
            assert full_path.exists(), (
                f"Ora prompt file not found: {full_path} (config key: {key})"
            )

    def test_ora_prompts_dir_exists(self, training_dir, config):
        prompts_dir = training_dir / config["paths"]["ora_prompts"]
        assert prompts_dir.exists()
        assert prompts_dir.is_dir()


class TestValidationRules:
    """Test that validation rules in config match Ora's actual tools/devices."""

    def test_valid_tools_not_empty(self, config):
        tools = config["validation"]["valid_tools"]
        assert len(tools) >= 8, f"Expected at least 8 tools, got {len(tools)}"

    def test_expected_tools_present(self, config):
        tools = set(config["validation"]["valid_tools"])
        expected = {
            "calculator", "timer", "alarm", "unit_converter",
            "list_timers", "list_alarms", "cancel_scheduled", "tool_help",
        }
        assert expected == tools, f"Tool mismatch. Missing: {expected - tools}, Extra: {tools - expected}"

    def test_valid_statuses(self, config):
        statuses = set(config["validation"]["valid_statuses"])
        expected = {"complete", "needs_info", "needs_confirmation", "error"}
        assert expected == statuses

    def test_valid_devices_not_empty(self, config):
        devices = config["validation"]["valid_devices"]
        assert len(devices) == 18, f"Expected 18 devices, got {len(devices)}"

    def test_device_categories_cover_all_devices(self, config):
        """Every device in valid_devices must appear in exactly one device_properties category."""
        all_listed = set(config["validation"]["valid_devices"])
        categorized = set()
        for category_info in config["validation"]["device_properties"].values():
            for device in category_info["devices"]:
                assert device not in categorized, f"Device {device} in multiple categories"
                categorized.add(device)
        assert all_listed == categorized, (
            f"Mismatch. In valid_devices but not categorized: {all_listed - categorized}. "
            f"Categorized but not in valid_devices: {categorized - all_listed}"
        )

    def test_tool_params_covers_all_tools(self, config):
        """Every valid tool must have an entry in tool_params."""
        tools = set(config["validation"]["valid_tools"])
        param_tools = set(config["validation"]["tool_params"].keys())
        assert tools == param_tools, (
            f"tool_params missing: {tools - param_tools}. "
            f"Extra in tool_params: {param_tools - tools}"
        )

    def test_tool_params_structure(self, config):
        """Each tool_params entry must have 'required' and 'optional' lists."""
        for tool, params in config["validation"]["tool_params"].items():
            assert "required" in params, f"Tool '{tool}' missing 'required' key"
            assert "optional" in params, f"Tool '{tool}' missing 'optional' key"
            assert isinstance(params["required"], list)
            assert isinstance(params["optional"], list)

    def test_device_property_types(self, config):
        """Each property must be a list (enum), dict with min/max (range), or 'any'."""
        for cat_name, cat_info in config["validation"]["device_properties"].items():
            for prop_name, prop_def in cat_info["properties"].items():
                valid = (
                    isinstance(prop_def, list)
                    or (isinstance(prop_def, dict) and "min" in prop_def and "max" in prop_def)
                    or prop_def == "any"
                )
                assert valid, (
                    f"Invalid property definition for {cat_name}.{prop_name}: {prop_def}"
                )


class TestSeedFiles:
    """Test that seed JSONL files exist and contain valid examples."""

    CATEGORIES = ["tool_calls", "device_commands", "conversation", "edge_cases"]

    def test_seed_files_exist(self, seeds_dir):
        for category in self.CATEGORIES:
            path = seeds_dir / f"{category}.jsonl"
            assert path.exists(), f"Seed file missing: {path}"

    def test_seed_files_not_empty(self, seeds_dir):
        for category in self.CATEGORIES:
            path = seeds_dir / f"{category}.jsonl"
            examples = self._load_jsonl(path)
            assert len(examples) > 0, f"Seed file empty: {path}"

    def test_seed_examples_have_required_keys(self, seeds_dir):
        for category in self.CATEGORIES:
            path = seeds_dir / f"{category}.jsonl"
            examples = self._load_jsonl(path)
            for i, ex in enumerate(examples):
                assert "user_input" in ex, f"{path.name} line {i+1}: missing 'user_input'"
                assert "expected_output" in ex, f"{path.name} line {i+1}: missing 'expected_output'"
                assert "category" in ex, f"{path.name} line {i+1}: missing 'category'"

    def test_seed_user_inputs_are_nonempty_strings(self, seeds_dir):
        for category in self.CATEGORIES:
            path = seeds_dir / f"{category}.jsonl"
            examples = self._load_jsonl(path)
            for i, ex in enumerate(examples):
                ui = ex["user_input"]
                assert isinstance(ui, str) and len(ui) > 0, (
                    f"{path.name} line {i+1}: user_input must be non-empty string, got {ui!r}"
                )

    def test_seed_expected_outputs_are_dicts(self, seeds_dir):
        for category in self.CATEGORIES:
            path = seeds_dir / f"{category}.jsonl"
            examples = self._load_jsonl(path)
            for i, ex in enumerate(examples):
                eo = ex["expected_output"]
                assert isinstance(eo, dict), (
                    f"{path.name} line {i+1}: expected_output must be dict, got {type(eo).__name__}"
                )

    def test_minimum_seed_counts(self, seeds_dir):
        """We need enough seeds to produce good generation prompts."""
        minimums = {
            "tool_calls": 10,
            "device_commands": 8,
            "conversation": 5,
            "edge_cases": 4,
        }
        for category, min_count in minimums.items():
            path = seeds_dir / f"{category}.jsonl"
            examples = self._load_jsonl(path)
            assert len(examples) >= min_count, (
                f"{path.name}: expected >= {min_count} seeds, got {len(examples)}"
            )

    @staticmethod
    def _load_jsonl(path: Path) -> list:
        examples = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(json.loads(line))
        return examples

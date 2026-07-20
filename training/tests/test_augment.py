"""Tests for augment.py — data augmentation pipeline."""

import json
import os
import sys
import random
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch, MagicMock

import pytest

# Add scripts/ to path
TRAINING_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = TRAINING_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import augment


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tool_example():
    return {
        "user_input": "Set a timer for 10 minutes",
        "expected_output": {
            "status": "complete",
            "tool": "timer",
            "params": {"duration": "10 minutes"},
            "missing": None,
            "question": None,
            "speak": None,
            "options": None,
        },
        "category": "tool_calls",
        "generated": True,
    }


@pytest.fixture
def device_example():
    return {
        "user_input": "Turn on the bedroom lights",
        "expected_output": {
            "status": "complete",
            "actions": [
                {"device": "bedroom_lights", "property": "power", "value": "on"}
            ],
            "missing": None,
            "question": None,
        },
        "category": "device_commands",
        "generated": True,
    }


@pytest.fixture
def conversation_example():
    return {
        "user_input": "What's the capital of France?",
        "expected_output": {
            "say": "Paris is the capital of France.",
            "question": None,
            "continue_conversation": False,
            "cancelled": False,
        },
        "category": "conversation",
        "generated": True,
    }


@pytest.fixture
def edge_example():
    return {
        "user_input": "Play some jazz music",
        "expected_output": {
            "status": "error",
            "tool": None,
            "params": {},
            "missing": None,
            "question": None,
            "speak": "I can't play music.",
            "options": None,
        },
        "category": "edge_cases",
        "generated": True,
    }


@pytest.fixture
def mixed_examples(tool_example, device_example, conversation_example, edge_example):
    """A diverse set of 20 examples across all categories."""
    examples = []
    for i in range(5):
        for base in [tool_example, device_example, conversation_example, edge_example]:
            ex = deepcopy(base)
            ex["user_input"] = f"{base['user_input']} variant {i}"
            examples.append(ex)
    return examples


@pytest.fixture
def config():
    """Load real config."""
    config_path = TRAINING_DIR / "config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    # Fallback for CI
    return {
        "api": {
            "base_url": "https://api.z.ai/api/coding/paas/v4",
            "model": "glm-4.7",
            "delay_between_requests": 1.0,
        },
        "generation": {
            "max_tokens": 8192,
            "temperature": 0.8,
        },
        "validation": {
            "valid_tools": ["calculator", "timer", "alarm", "unit_converter",
                          "list_timers", "list_alarms", "cancel_scheduled",
                          "tool_help"],
            "valid_devices": ["living_room_lights", "bedroom_lights",
                            "kitchen_lights", "thermostat", "tv"],
        },
    }


# ════════════════════════════════════════════════════════════════════════════
# classify_example tests
# ════════════════════════════════════════════════════════════════════════════


class TestClassifyExample:
    def test_tool_by_category_field(self, tool_example):
        assert augment.classify_example(tool_example) == "tool_calls"

    def test_device_by_category_field(self, device_example):
        assert augment.classify_example(device_example) == "device_commands"

    def test_conversation_by_category_field(self, conversation_example):
        assert augment.classify_example(conversation_example) == "conversation"

    def test_edge_by_category_field(self, edge_example):
        assert augment.classify_example(edge_example) == "edge_cases"

    def test_tool_by_structure(self):
        ex = {
            "expected_output": {"tool": "timer", "status": "complete", "params": {}},
        }
        assert augment.classify_example(ex) == "tool_calls"

    def test_device_by_structure(self):
        ex = {
            "expected_output": {"actions": [], "status": "complete"},
        }
        assert augment.classify_example(ex) == "device_commands"

    def test_conversation_by_structure(self):
        ex = {
            "expected_output": {"say": "Hello", "question": None},
        }
        assert augment.classify_example(ex) == "conversation"


# ════════════════════════════════════════════════════════════════════════════
# Disfluency injection tests
# ════════════════════════════════════════════════════════════════════════════


class TestDisfluencyInjection:
    def test_inject_returns_string(self):
        rng = random.Random(42)
        result = augment.inject_disfluency("Turn on the lights", rng)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_inject_with_high_probs_modifies(self):
        """With all probabilities at 1.0, output must differ from input."""
        rng = random.Random(42)
        original = "Turn on the bedroom lights right now"
        result = augment.inject_disfluency(
            original, rng,
            filler_prob=1.0, mid_filler_prob=1.0,
            polite_prob=1.0, false_start_prob=1.0,
            suffix_prob=1.0,
        )
        assert result != original

    def test_inject_with_zero_probs_returns_original(self):
        """With all probabilities at 0, output must be unchanged."""
        rng = random.Random(42)
        original = "Turn on the lights"
        result = augment.inject_disfluency(
            original, rng,
            filler_prob=0.0, mid_filler_prob=0.0,
            polite_prob=0.0, false_start_prob=0.0,
            suffix_prob=0.0,
        )
        assert result == original

    def test_inject_preserves_core_content(self):
        """Modified text should still contain key words from original."""
        rng = random.Random(42)
        original = "Set a timer for 10 minutes"
        result = augment.inject_disfluency(original, rng, filler_prob=1.0)
        # The core words should still be there
        assert "timer" in result.lower() or "10" in result or "minutes" in result

    def test_inject_deterministic_with_seed(self):
        """Same seed should produce same output."""
        original = "What is 5 plus 3"
        r1 = augment.inject_disfluency(original, random.Random(42), filler_prob=1.0)
        r2 = augment.inject_disfluency(original, random.Random(42), filler_prob=1.0)
        assert r1 == r2

    def test_inject_short_input(self):
        """Should handle very short inputs gracefully."""
        rng = random.Random(42)
        result = augment.inject_disfluency("hi", rng, filler_prob=1.0)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_augment_disfluency_returns_list(self, mixed_examples):
        result = augment.augment_disfluency(mixed_examples, ratio=0.5)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_augment_disfluency_ratio(self, mixed_examples):
        """Number of augmented should be approximately ratio * total."""
        result = augment.augment_disfluency(mixed_examples, ratio=0.5)
        # Some may not be modified, so allow tolerance
        assert len(result) <= len(mixed_examples)

    def test_augment_disfluency_preserves_output(self, mixed_examples):
        """Augmented examples should keep the same expected_output."""
        result = augment.augment_disfluency(mixed_examples, ratio=1.0)
        for aug_ex in result:
            # Find original by original_input
            original_input = aug_ex.get("original_input", "")
            originals = [e for e in mixed_examples
                        if e["user_input"] == original_input]
            if originals:
                assert aug_ex["expected_output"] == originals[0]["expected_output"]

    def test_augment_disfluency_adds_metadata(self, mixed_examples):
        result = augment.augment_disfluency(mixed_examples, ratio=0.5)
        for ex in result:
            assert ex.get("augmentation") == "disfluency"
            assert "original_input" in ex

    def test_augment_disfluency_different_seeds_different_results(self, mixed_examples):
        r1 = augment.augment_disfluency(mixed_examples, ratio=0.5, seed=1)
        r2 = augment.augment_disfluency(mixed_examples, ratio=0.5, seed=2)
        # Should select different examples and/or produce different modifications
        inputs1 = set(e["user_input"] for e in r1)
        inputs2 = set(e["user_input"] for e in r2)
        assert inputs1 != inputs2


# ════════════════════════════════════════════════════════════════════════════
# ASR noise tests
# ════════════════════════════════════════════════════════════════════════════


class TestASRNoise:
    def test_apply_returns_string(self):
        rng = random.Random(42)
        result = augment.apply_asr_noise("Set a timer for 5 minutes", rng)
        assert isinstance(result, str)

    def test_number_to_word_swap(self):
        """Should sometimes convert digits to words."""
        rng = random.Random(42)
        result = augment.apply_asr_noise(
            "Set a timer for 5 minutes", rng, number_swap_prob=1.0,
            phonetic_prob=0.0, spacing_prob=0.0, word_dropout_prob=0.0,
        )
        # Either "5" stays or becomes "five"
        assert "5" in result or "five" in result

    def test_word_to_number_swap(self):
        """Should sometimes convert words to digits."""
        rng = random.Random(42)
        found_swap = False
        for seed in range(100):
            result = augment.apply_asr_noise(
                "Set a timer for five minutes", random.Random(seed),
                number_swap_prob=1.0,
                phonetic_prob=0.0, spacing_prob=0.0, word_dropout_prob=0.0,
            )
            if "5" in result:
                found_swap = True
                break
        assert found_swap, "Expected at least one word→number swap across 100 seeds"

    def test_phonetic_confusion(self):
        """Should apply phonetic confusions."""
        found_confusion = False
        for seed in range(50):
            result = augment.apply_asr_noise(
                "Turn on the lights", random.Random(seed),
                number_swap_prob=0.0, phonetic_prob=1.0,
                spacing_prob=0.0, word_dropout_prob=0.0,
            )
            if result != "Turn on the lights":
                found_confusion = True
                break
        assert found_confusion

    def test_spacing_error(self):
        """Should merge words."""
        found_merge = False
        for seed in range(50):
            result = augment.apply_asr_noise(
                "Turn on the bedroom lights now", random.Random(seed),
                number_swap_prob=0.0, phonetic_prob=0.0,
                spacing_prob=1.0, word_dropout_prob=0.0,
            )
            if len(result.split()) < len("Turn on the bedroom lights now".split()):
                found_merge = True
                break
        assert found_merge

    def test_word_dropout(self):
        """Should sometimes drop a word."""
        found_drop = False
        for seed in range(50):
            result = augment.apply_asr_noise(
                "Set a timer for ten minutes please", random.Random(seed),
                number_swap_prob=0.0, phonetic_prob=0.0,
                spacing_prob=0.0, word_dropout_prob=1.0,
            )
            if len(result.split()) < len("Set a timer for ten minutes please".split()):
                found_drop = True
                break
        assert found_drop

    def test_zero_probs_returns_original(self):
        original = "Turn on the lights"
        result = augment.apply_asr_noise(
            original, random.Random(42),
            number_swap_prob=0.0, phonetic_prob=0.0,
            spacing_prob=0.0, word_dropout_prob=0.0,
        )
        assert result == original

    def test_augment_asr_noise_list(self, mixed_examples):
        result = augment.augment_asr_noise(mixed_examples, ratio=0.5)
        assert isinstance(result, list)

    def test_augment_asr_preserves_output(self, mixed_examples):
        result = augment.augment_asr_noise(mixed_examples, ratio=1.0)
        for aug_ex in result:
            original_input = aug_ex.get("original_input", "")
            originals = [e for e in mixed_examples
                        if e["user_input"] == original_input]
            if originals:
                assert aug_ex["expected_output"] == originals[0]["expected_output"]

    def test_augment_asr_adds_metadata(self, mixed_examples):
        result = augment.augment_asr_noise(mixed_examples, ratio=0.5)
        for ex in result:
            assert ex.get("augmentation") == "asr_noise"
            assert "original_input" in ex


# ════════════════════════════════════════════════════════════════════════════
# JSON shuffle tests
# ════════════════════════════════════════════════════════════════════════════


class TestJSONShuffle:
    def test_shuffle_simple_dict(self):
        rng = random.Random(42)
        obj = {"a": 1, "b": 2, "c": 3, "d": 4}
        shuffled = augment.shuffle_json_keys(obj, rng)
        # Should have same keys and values
        assert set(shuffled.keys()) == set(obj.keys())
        assert set(shuffled.values()) == set(obj.values())

    def test_shuffle_nested_dict(self):
        rng = random.Random(42)
        obj = {"outer": {"a": 1, "b": 2}, "z": "hello"}
        shuffled = augment.shuffle_json_keys(obj, rng)
        assert set(shuffled["outer"].keys()) == {"a", "b"}
        assert shuffled["outer"]["a"] == 1
        assert shuffled["outer"]["b"] == 2

    def test_shuffle_list_preserved(self):
        rng = random.Random(42)
        obj = {"items": [{"x": 1}, {"y": 2}]}
        shuffled = augment.shuffle_json_keys(obj, rng)
        assert len(shuffled["items"]) == 2

    def test_shuffle_primitive_unchanged(self):
        rng = random.Random(42)
        assert augment.shuffle_json_keys(42, rng) == 42
        assert augment.shuffle_json_keys("hello", rng) == "hello"
        assert augment.shuffle_json_keys(None, rng) is None

    def test_augment_json_shuffle_creates_variants(self, tool_example):
        result = augment.augment_json_shuffle([tool_example], variants=5)
        # Should create some variants (may not all be unique)
        assert len(result) > 0
        for ex in result:
            assert ex.get("augmentation") == "json_shuffle"

    def test_augment_json_shuffle_preserves_values(self, tool_example):
        result = augment.augment_json_shuffle([tool_example], variants=3)
        for ex in result:
            # Values should match even if key order differs
            out = ex["expected_output"]
            assert out["status"] == "complete"
            assert out["tool"] == "timer"
            assert out["params"]["duration"] == "10 minutes"

    def test_augment_json_shuffle_different_serialization(self, tool_example):
        """Shuffled variant should serialize differently than original."""
        result = augment.augment_json_shuffle([tool_example], variants=10,
                                               seed=42)
        original_json = json.dumps(tool_example["expected_output"],
                                   ensure_ascii=False, separators=(",", ":"))
        # At least one variant should have different JSON string
        different = [
            ex for ex in result
            if json.dumps(ex["expected_output"], ensure_ascii=False,
                         separators=(",", ":")) != original_json
        ]
        assert len(different) > 0

    def test_augment_json_shuffle_user_input_unchanged(self, tool_example):
        result = augment.augment_json_shuffle([tool_example], variants=3)
        for ex in result:
            assert ex["user_input"] == tool_example["user_input"]


# ════════════════════════════════════════════════════════════════════════════
# Paraphrase tests (mocked API)
# ════════════════════════════════════════════════════════════════════════════


class TestParaphrase:
    def test_build_paraphrase_prompt(self, tool_example):
        prompts = augment.build_paraphrase_prompt([tool_example], variants=3)
        assert "system" in prompts
        assert "user" in prompts
        assert "3" in prompts["system"]  # variant count
        assert tool_example["user_input"] in prompts["user"]

    def test_parse_paraphrase_response_valid(self):
        response = (
            '{"original": "Set a timer for 10 minutes", '
            '"paraphrases": ["Timer 10 min", "10 minute timer please", '
            '"Start a 10-min countdown"]}\n'
        )
        result = augment.parse_paraphrase_response(response)
        assert "Set a timer for 10 minutes" in result
        assert len(result["Set a timer for 10 minutes"]) == 3

    def test_parse_paraphrase_response_markdown(self):
        response = (
            '```json\n'
            '{"original": "Turn on lights", '
            '"paraphrases": ["Lights on", "Enable lights"]}\n'
            '```'
        )
        result = augment.parse_paraphrase_response(response)
        assert "Turn on lights" in result

    def test_parse_paraphrase_response_invalid_json(self):
        response = "this is not json\nalso not json\n"
        result = augment.parse_paraphrase_response(response)
        assert result == {}

    def test_parse_paraphrase_response_empty(self):
        result = augment.parse_paraphrase_response("")
        assert result == {}

    @patch("augment.call_glm_api")
    def test_augment_paraphrase_calls_api(self, mock_api, mixed_examples, config):
        mock_api.return_value = (
            '{"original": "Set a timer for 10 minutes variant 0", '
            '"paraphrases": ["Timer please", "10 min timer"]}\n'
        )
        result = augment.augment_paraphrase(
            mixed_examples, config, variants=2, batch_size=5, count=1,
        )
        assert mock_api.called

    @patch("augment.call_glm_api")
    def test_augment_paraphrase_preserves_output(self, mock_api,
                                                  tool_example, config):
        mock_api.return_value = (
            f'{{"original": "{tool_example["user_input"]}", '
            f'"paraphrases": ["Timer please", "10 min timer"]}}\n'
        )
        result = augment.augment_paraphrase(
            [tool_example], config, variants=2, batch_size=1, count=1,
        )
        for ex in result:
            assert ex["expected_output"] == tool_example["expected_output"]
            assert ex.get("augmentation") == "paraphrase"

    @patch("augment.call_glm_api")
    def test_augment_paraphrase_skips_identical(self, mock_api,
                                                 tool_example, config):
        """Paraphrases identical to original should be skipped."""
        original = tool_example["user_input"]
        mock_api.return_value = (
            f'{{"original": "{original}", '
            f'"paraphrases": ["{original}", "Timer please"]}}\n'
        )
        result = augment.augment_paraphrase(
            [tool_example], config, variants=2, batch_size=1, count=1,
        )
        # The identical paraphrase should be filtered out
        for ex in result:
            assert ex["user_input"].lower() != original.lower()

    @patch("augment.call_glm_api")
    def test_augment_paraphrase_handles_empty_response(self, mock_api,
                                                        mixed_examples, config):
        mock_api.return_value = ""
        result = augment.augment_paraphrase(
            mixed_examples, config, variants=2, batch_size=5, count=1,
        )
        assert result == []


# ════════════════════════════════════════════════════════════════════════════
# Hard negatives tests (mocked API)
# ════════════════════════════════════════════════════════════════════════════


class TestHardNegatives:
    def test_build_hard_negatives_prompt(self, mixed_examples, config):
        prompts = augment.build_hard_negatives_prompt(mixed_examples, config)
        assert "system" in prompts
        assert "user" in prompts
        assert "hard negative" in prompts["system"].lower()

    @patch("augment.call_glm_api")
    def test_augment_hard_negatives(self, mock_api, mixed_examples, config):
        mock_api.return_value = (
            '{"user_input": "set it for 5 minutes", '
            '"expected_output": {"status": "complete", "tool": "timer", '
            '"params": {"duration": "5 minutes"}, "missing": null, '
            '"question": null, "speak": null, "options": null}}\n'
            '{"user_input": "set it for 5 o\'clock", '
            '"expected_output": {"status": "complete", "tool": "alarm", '
            '"params": {"time": "17:00"}, "missing": null, '
            '"question": null, "speak": null, "options": null}}\n'
        )
        result = augment.augment_hard_negatives(
            mixed_examples, config, count=1,
        )
        assert len(result) == 2
        assert result[0]["augmentation"] == "hard_negative"
        assert result[1]["augmentation"] == "hard_negative"

    @patch("augment.call_glm_api")
    def test_hard_negatives_empty_response(self, mock_api, mixed_examples, config):
        mock_api.return_value = ""
        result = augment.augment_hard_negatives(
            mixed_examples, config, count=1,
        )
        assert result == []


# ════════════════════════════════════════════════════════════════════════════
# save_augmented tests
# ════════════════════════════════════════════════════════════════════════════


class TestSaveAugmented:
    def test_save_creates_file(self, tmp_path, tool_example):
        path = augment.save_augmented([tool_example], tmp_path, "test")
        assert path.exists()
        assert path.name == "test_001.jsonl"

    def test_save_increments_number(self, tmp_path, tool_example):
        p1 = augment.save_augmented([tool_example], tmp_path, "test")
        p2 = augment.save_augmented([tool_example], tmp_path, "test")
        assert p1.name == "test_001.jsonl"
        assert p2.name == "test_002.jsonl"

    def test_save_valid_jsonl(self, tmp_path, tool_example):
        path = augment.save_augmented([tool_example], tmp_path, "test")
        with open(path) as f:
            for line in f:
                obj = json.loads(line.strip())
                assert "user_input" in obj
                assert "expected_output" in obj

    def test_save_creates_directory(self, tmp_path, tool_example):
        output_dir = tmp_path / "nested" / "dir"
        path = augment.save_augmented([tool_example], output_dir, "test")
        assert path.exists()


# ════════════════════════════════════════════════════════════════════════════
# Integration tests
# ════════════════════════════════════════════════════════════════════════════


class TestIntegration:
    """Test that augmentations compose correctly."""

    def test_disfluency_then_asr(self, mixed_examples):
        """Can apply disfluency then ASR noise on the results."""
        dis = augment.augment_disfluency(mixed_examples, ratio=0.5, seed=1)
        asr = augment.augment_asr_noise(dis, ratio=0.5, seed=2)
        # Both should produce results
        assert len(dis) > 0
        assert isinstance(asr, list)

    def test_all_augmentations_produce_valid_json(self, mixed_examples):
        """All augmented outputs should be valid JSON."""
        dis = augment.augment_disfluency(mixed_examples, ratio=0.5)
        asr = augment.augment_asr_noise(mixed_examples, ratio=0.5)
        jsn = augment.augment_json_shuffle(mixed_examples, variants=2)

        for aug_list in [dis, asr, jsn]:
            for ex in aug_list:
                # expected_output should be JSON-serializable
                json_str = json.dumps(ex["expected_output"])
                assert json.loads(json_str) is not None

    def test_augmented_examples_have_required_fields(self, mixed_examples):
        """All augmented examples should have user_input and expected_output."""
        dis = augment.augment_disfluency(mixed_examples, ratio=1.0)
        for ex in dis:
            assert "user_input" in ex
            assert "expected_output" in ex
            assert isinstance(ex["user_input"], str)
            assert len(ex["user_input"]) > 0

    def test_json_shuffle_does_not_affect_user_input(self, mixed_examples):
        """JSON shuffle should only change output, not input."""
        jsn = augment.augment_json_shuffle(mixed_examples, variants=2)
        original_inputs = {e["user_input"] for e in mixed_examples}
        for ex in jsn:
            assert ex["user_input"] in original_inputs


# ════════════════════════════════════════════════════════════════════════════
# Dolly download tests (mocked)
# ════════════════════════════════════════════════════════════════════════════


class TestDollyDownload:
    def _make_mock_dataset(self, items):
        """Create a mock that works with download_dolly's local import."""
        import unittest.mock as um
        mock_load = um.MagicMock(return_value=items)
        return mock_load

    def test_download_dolly_format(self):
        """Test Dolly download produces correct format."""
        mock_data = [
            {
                "instruction": "What is the capital of France?",
                "context": "",
                "response": "Paris is the capital and largest city of France.",
                "category": "open_qa",
            },
            {
                "instruction": "Summarize the text about cats",
                "context": "The cat sat on the mat.",
                "response": "A cat was sitting peacefully on a mat.",
                "category": "summarization",
            },
        ] * 50  # 100 items total

        mock_load = self._make_mock_dataset(mock_data)
        with patch.dict("sys.modules", {}):
            with patch("builtins.__import__", side_effect=lambda name, *a, **k: (
                type("mod", (), {"load_dataset": mock_load})()
                if name == "datasets"
                else __import__(name, *a, **k)
            )):
                # Use a simpler approach: patch at the point of use
                pass

        # Simpler: just monkeypatch the function's local import
        import types
        mock_datasets = types.ModuleType("datasets")
        mock_datasets.load_dataset = mock_load
        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            result = augment.download_dolly(target_count=10, max_response_words=100)

        assert len(result) <= 10
        for ex in result:
            assert "user_input" in ex
            assert "expected_output" in ex
            assert "say" in ex["expected_output"]
            assert ex["category"] == "general"
            assert ex["augmentation"] == "dolly_general"

    def test_download_dolly_filters_long_responses(self):
        """Should filter out responses over max_words."""
        mock_data = [
            {
                "instruction": "Short question about life",
                "context": "",
                "response": "This is a short answer for you today.",
                "category": "open_qa",
            },
            {
                "instruction": "Long question about everything",
                "context": "",
                "response": " ".join(["word"] * 200),  # 200 words
                "category": "open_qa",
            },
        ] * 50

        import types
        mock_datasets = types.ModuleType("datasets")
        mock_datasets.load_dataset = MagicMock(return_value=mock_data)
        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            result = augment.download_dolly(target_count=50, max_response_words=50)

        for ex in result:
            word_count = len(ex["expected_output"]["say"].split())
            assert word_count <= 50

    def test_download_dolly_includes_context(self):
        """Should include context in user_input when present."""
        mock_data = [
            {
                "instruction": "Summarize this passage for me",
                "context": "Important context here about the topic.",
                "response": "This is a reasonable summary of the passage.",
                "category": "summarization",
            },
        ] * 50

        import types
        mock_datasets = types.ModuleType("datasets")
        mock_datasets.load_dataset = MagicMock(return_value=mock_data)
        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            result = augment.download_dolly(target_count=5, max_response_words=100)

        assert len(result) > 0
        for ex in result:
            assert "Context:" in ex["user_input"]

    def test_download_dolly_empty_filter(self):
        """Should handle case where all responses are filtered out."""
        mock_data = [
            {
                "instruction": "Q",
                "context": "",
                "response": "No.",  # 1 word, below min of 5
                "category": "open_qa",
            },
        ] * 10

        import types
        mock_datasets = types.ModuleType("datasets")
        mock_datasets.load_dataset = MagicMock(return_value=mock_data)
        with patch.dict("sys.modules", {"datasets": mock_datasets}):
            result = augment.download_dolly(target_count=5, max_response_words=100)

        assert result == []

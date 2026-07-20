"""Tests for fine_tune.py — MLX-LM QLoRA fine-tuning wrapper."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Add scripts/ to path
TRAINING_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = TRAINING_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import fine_tune
import prepare


# ============================================================
# Tests for sharegpt_to_mlx_chat conversion (in prepare.py)
# ============================================================

class TestShareGPTToMLXChat:
    """Test conversion from ShareGPT format to mlx-lm chat format."""

    def test_basic_conversion(self):
        sharegpt = {
            "conversations": [
                {"from": "system", "value": "You are a helpful assistant."},
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi there!"},
            ]
        }
        result = prepare.sharegpt_to_mlx_chat(sharegpt)

        assert "messages" in result
        assert len(result["messages"]) == 3
        assert result["messages"][0] == {"role": "system", "content": "You are a helpful assistant."}
        assert result["messages"][1] == {"role": "user", "content": "Hello"}
        assert result["messages"][2] == {"role": "assistant", "content": "Hi there!"}

    def test_role_mapping(self):
        """Verify all role mappings: system→system, human→user, gpt→assistant."""
        sharegpt = {
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "usr"},
                {"from": "gpt", "value": "ast"},
            ]
        }
        result = prepare.sharegpt_to_mlx_chat(sharegpt)
        roles = [m["role"] for m in result["messages"]]
        assert roles == ["system", "user", "assistant"]

    def test_preserves_content(self):
        """Content should be copied exactly, including special characters."""
        content_with_json = '{"status":"complete","tool":"calculator","params":{"expression":"5+3"}}'
        sharegpt = {
            "conversations": [
                {"from": "system", "value": "Parse commands"},
                {"from": "human", "value": "What's 5+3?"},
                {"from": "gpt", "value": content_with_json},
            ]
        }
        result = prepare.sharegpt_to_mlx_chat(sharegpt)
        assert result["messages"][2]["content"] == content_with_json

    def test_long_system_prompt(self):
        """System prompts can be very long (Ora's are ~20K chars)."""
        long_prompt = "x" * 25000
        sharegpt = {
            "conversations": [
                {"from": "system", "value": long_prompt},
                {"from": "human", "value": "test"},
                {"from": "gpt", "value": "response"},
            ]
        }
        result = prepare.sharegpt_to_mlx_chat(sharegpt)
        assert len(result["messages"][0]["content"]) == 25000

    def test_no_conversations_key(self):
        """Should not crash on unexpected keys."""
        result = prepare.sharegpt_to_mlx_chat({"conversations": []})
        assert result == {"messages": []}

    def test_result_is_valid_jsonl(self):
        """The result should be serializable to valid JSON (for JSONL output)."""
        sharegpt = {
            "conversations": [
                {"from": "system", "value": "System prompt with \"quotes\" and\nnewlines"},
                {"from": "human", "value": "Input with émojis and üñíçödé"},
                {"from": "gpt", "value": '{"key": "value"}'},
            ]
        }
        result = prepare.sharegpt_to_mlx_chat(sharegpt)
        serialized = json.dumps(result, ensure_ascii=False)
        deserialized = json.loads(serialized)
        assert deserialized == result


# ============================================================
# Tests for fine_tune.py config loading
# ============================================================

class TestLoraConfigLoading:
    """Test LoRA config YAML loading."""

    def test_config_exists(self):
        """lora_config.yaml should exist in scripts/."""
        assert fine_tune.LORA_CONFIG.exists(), f"LoRA config not found: {fine_tune.LORA_CONFIG}"

    def test_config_loads(self):
        config = fine_tune.load_lora_config()
        assert isinstance(config, dict)

    def test_config_has_model(self):
        config = fine_tune.load_lora_config()
        assert "model" in config
        assert "Qwen" in config["model"] or "qwen" in config["model"].lower()

    def test_config_has_lora_params(self):
        config = fine_tune.load_lora_config()
        assert "lora_parameters" in config
        lora = config["lora_parameters"]
        assert "keys" in lora
        assert "rank" in lora
        assert "scale" in lora
        assert "dropout" in lora

    def test_lora_rank_is_8(self):
        """Rank 8: v3 — 3x data removes overfitting risk; 3 schemas need capacity."""
        config = fine_tune.load_lora_config()
        assert config["lora_parameters"]["rank"] == 8

    def test_lora_scale_is_2(self):
        """scale=2.0 — standard alpha=2*rank=16, scale=alpha/rank=2.0."""
        config = fine_tune.load_lora_config()
        assert config["lora_parameters"]["scale"] == 2.0

    def test_lora_dropout_is_005(self):
        """Dropout 0.05 — reduced from 0.15 to avoid over-regularization."""
        config = fine_tune.load_lora_config()
        assert config["lora_parameters"]["dropout"] == 0.05

    def test_lora_keys_cover_all_targets(self):
        """Should target q, k, v, o projections + MLP layers."""
        config = fine_tune.load_lora_config()
        keys = config["lora_parameters"]["keys"]
        expected = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
        assert set(keys) == expected

    def test_config_has_lr_schedule(self):
        config = fine_tune.load_lora_config()
        assert "lr_schedule" in config
        sched = config["lr_schedule"]
        assert sched["name"] == "cosine_decay"
        assert "warmup" in sched

    def test_max_seq_length_fits_data(self):
        """Should be 1200 — v5 review found 25 examples exceed 1024 (max 1142)."""
        config = fine_tune.load_lora_config()
        assert config["max_seq_length"] == 1200

    def test_batch_size_and_grad_accum(self):
        """Effective batch = batch_size * grad_accumulation_steps = 8.
        
        Research: effective batch >16 hurts with small datasets (~1K examples).
        """
        config = fine_tune.load_lora_config()
        effective = config["batch_size"] * config["grad_accumulation_steps"]
        assert effective == 8

    def test_seed_is_set(self):
        config = fine_tune.load_lora_config()
        assert config["seed"] == 42


# ============================================================
# Tests for path resolution
# ============================================================

class TestPathResolution:
    """Test path resolution logic."""

    def test_data_path_resolves(self):
        config = fine_tune.load_lora_config()
        path = fine_tune.resolve_data_path(config)
        assert path.is_absolute()
        assert "final" in str(path)
        assert "mlx" in str(path)

    def test_adapter_path_resolves(self):
        config = fine_tune.load_lora_config()
        path = fine_tune.resolve_adapter_path(config)
        assert path.is_absolute()
        assert "adapters" in str(path)


# ============================================================
# Tests for data validation
# ============================================================

class TestDataValidation:
    """Test training data validation."""

    def test_validate_missing_data(self, tmp_path):
        """Should fail if train.jsonl doesn't exist."""
        assert not fine_tune.validate_data(tmp_path)

    def test_validate_valid_data(self, tmp_path):
        """Should pass with valid mlx-lm chat format data."""
        train_file = tmp_path / "train.jsonl"
        example = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        }
        train_file.write_text(json.dumps(example) + "\n")
        assert fine_tune.validate_data(tmp_path)

    def test_validate_wrong_format(self, tmp_path):
        """Should fail if data is in ShareGPT format instead of mlx-lm."""
        train_file = tmp_path / "train.jsonl"
        example = {
            "conversations": [
                {"from": "system", "value": "You are helpful."},
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        train_file.write_text(json.dumps(example) + "\n")
        assert not fine_tune.validate_data(tmp_path)

    def test_validate_empty_file(self, tmp_path):
        """Should fail on empty training file."""
        (tmp_path / "train.jsonl").write_text("")
        assert not fine_tune.validate_data(tmp_path)

    def test_validate_invalid_json(self, tmp_path):
        """Should fail on invalid JSON."""
        (tmp_path / "train.jsonl").write_text("not json\n")
        assert not fine_tune.validate_data(tmp_path)


# ============================================================
# Tests for command building
# ============================================================

class TestCommandBuilding:
    """Test mlx_lm.lora command construction."""

    def _make_args(self, **kwargs):
        """Create a mock args namespace."""
        defaults = {
            "iters": None,
            "batch_size": None,
            "lr": None,
            "resume": False,
            "eval_only": False,
            "grad_checkpoint": False,
            "no_neftune": False,
            "neftune_alpha": 5.0,
        }
        defaults.update(kwargs)
        return type("Args", (), defaults)()

    def test_basic_train_command(self):
        config = fine_tune.load_lora_config()
        args = self._make_args()
        cmd = fine_tune.build_command(config, args)

        assert "--train" in cmd
        assert "--mask-prompt" in cmd
        assert "--config" in cmd
        assert "--data" in cmd
        assert "--adapter-path" in cmd

    def test_eval_only_command(self):
        config = fine_tune.load_lora_config()
        args = self._make_args(eval_only=True)
        cmd = fine_tune.build_command(config, args)

        assert "--test" in cmd
        assert "--train" not in cmd
        assert "--mask-prompt" not in cmd

    def test_iters_override(self):
        config = fine_tune.load_lora_config()
        args = self._make_args(iters=300)
        cmd = fine_tune.build_command(config, args)

        idx = cmd.index("--iters")
        assert cmd[idx + 1] == "300"

    def test_batch_size_override(self):
        config = fine_tune.load_lora_config()
        args = self._make_args(batch_size=2)
        cmd = fine_tune.build_command(config, args)

        idx = cmd.index("--batch-size")
        assert cmd[idx + 1] == "2"

    def test_lr_override(self):
        config = fine_tune.load_lora_config()
        args = self._make_args(lr=1e-5)
        cmd = fine_tune.build_command(config, args)

        idx = cmd.index("--learning-rate")
        assert cmd[idx + 1] == "1e-05"

    def test_grad_checkpoint_flag(self):
        config = fine_tune.load_lora_config()
        args = self._make_args(grad_checkpoint=True)
        cmd = fine_tune.build_command(config, args)

        assert "--grad-checkpoint" in cmd

    def test_resume_without_adapter(self):
        """Should warn but not crash when resuming without existing adapter."""
        config = fine_tune.load_lora_config()
        args = self._make_args(resume=True)
        # This should not add --resume-adapter-file if the file doesn't exist
        cmd = fine_tune.build_command(config, args)
        # It may or may not have --resume-adapter-file depending on whether
        # adapters/ exists. Just verify it doesn't crash.
        assert isinstance(cmd, list)

    def test_command_uses_python_executable(self):
        config = fine_tune.load_lora_config()
        args = self._make_args()
        cmd = fine_tune.build_command(config, args)

        assert cmd[0] == sys.executable
        assert cmd[1] == "-m"
        assert cmd[2] == "mlx_lm.lora"


# ============================================================
# Tests for config summary printing
# ============================================================

class TestConfigSummary:
    """Test that config summary prints without errors."""

    def test_print_summary_default(self, capsys):
        config = fine_tune.load_lora_config()
        args = type("Args", (), {
            "iters": None, "batch_size": None, "lr": None,
            "resume": False, "eval_only": False, "grad_checkpoint": False,
            "no_neftune": False, "neftune_alpha": 5.0,
        })()
        fine_tune.print_config_summary(config, args)
        captured = capsys.readouterr()
        assert "Qwen" in captured.out
        assert "LoRA rank" in captured.out
        assert "28" in captured.out
        assert "NEFTune" in captured.out

    def test_print_summary_with_overrides(self, capsys):
        config = fine_tune.load_lora_config()
        args = type("Args", (), {
            "iters": 100, "batch_size": 2, "lr": 1e-5,
            "resume": False, "eval_only": False, "grad_checkpoint": True,
            "no_neftune": False, "neftune_alpha": 5.0,
        })()
        fine_tune.print_config_summary(config, args)
        captured = capsys.readouterr()
        assert "100" in captured.out

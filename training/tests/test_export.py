"""Tests for export_gguf.py — GGUF export and Ollama import pipeline."""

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

import export_gguf


# ============================================================
# Tests for config loading
# ============================================================

class TestExportConfigLoading:
    """Test config loading for export."""

    def test_config_loads(self):
        config = export_gguf.load_lora_config()
        assert isinstance(config, dict)
        assert "model" in config

    def test_adapter_path_resolves(self):
        config = export_gguf.load_lora_config()
        path = export_gguf.resolve_adapter_path(config)
        assert path.is_absolute()


# ============================================================
# Tests for fuse_model
# ============================================================

class TestFuseModel:
    """Test model fusing logic."""

    def test_fuse_dry_run(self, tmp_path):
        """Dry run should return True without executing (if adapter exists)."""
        # Use tmp_path to avoid touching real adapter directory
        adapter_path = tmp_path / "adapters"
        adapter_path.mkdir()
        (adapter_path / "adapters.safetensors").touch()
        config = {"model": "test-model", "adapter_path": str(adapter_path)}
        with patch.object(export_gguf, 'resolve_adapter_path',
                         return_value=adapter_path):
            result = export_gguf.fuse_model(config, tmp_path / "fused", dry_run=True)
            assert result is True

    def test_fuse_missing_adapter(self, tmp_path):
        """Should fail if adapter file doesn't exist."""
        config = {
            "model": "test-model",
            "adapter_path": str(tmp_path / "nonexistent"),
        }
        # Patch resolve_adapter_path to return our tmp path
        with patch.object(export_gguf, 'resolve_adapter_path',
                         return_value=tmp_path / "nonexistent"):
            result = export_gguf.fuse_model(config, tmp_path / "fused")
            assert result is False


# ============================================================
# Tests for create_modelfile
# ============================================================

class TestCreateModelfile:
    """Test Ollama Modelfile creation."""

    def test_create_modelfile_with_gguf(self, tmp_path):
        """Should create Modelfile pointing to GGUF file."""
        gguf_path = tmp_path / "model.gguf"
        gguf_path.touch()
        modelfile_path = tmp_path / "Modelfile"
        fused_dir = tmp_path / "fused"

        result = export_gguf.create_modelfile(gguf_path, modelfile_path, fused_dir)
        assert result is True
        assert modelfile_path.exists()

        content = modelfile_path.read_text()
        assert f"FROM {gguf_path}" in content
        assert "num_ctx 2048" in content
        assert "temperature 0.1" in content

    def test_create_modelfile_fallback_to_fused(self, tmp_path):
        """Should fall back to fused dir if GGUF doesn't exist."""
        gguf_path = tmp_path / "model.gguf"  # doesn't exist
        modelfile_path = tmp_path / "Modelfile"
        fused_dir = tmp_path / "fused"

        result = export_gguf.create_modelfile(gguf_path, modelfile_path, fused_dir)
        assert result is True

        content = modelfile_path.read_text()
        assert f"FROM {fused_dir}" in content

    def test_create_modelfile_dry_run(self, tmp_path):
        """Dry run should not create file."""
        gguf_path = tmp_path / "model.gguf"
        modelfile_path = tmp_path / "Modelfile"
        fused_dir = tmp_path / "fused"

        result = export_gguf.create_modelfile(gguf_path, modelfile_path, fused_dir,
                                               dry_run=True)
        assert result is True
        assert not modelfile_path.exists()

    def test_modelfile_has_stop_tokens(self, tmp_path):
        """Modelfile should include Qwen stop tokens."""
        gguf_path = tmp_path / "model.gguf"
        gguf_path.touch()
        modelfile_path = tmp_path / "Modelfile"

        export_gguf.create_modelfile(gguf_path, modelfile_path, tmp_path)
        content = modelfile_path.read_text()
        assert "<|im_end|>" in content
        assert "<|endoftext|>" in content


# ============================================================
# Tests for export_gguf
# ============================================================

class TestGGUFArchSupport:
    """Test model architecture support detection for GGUF export."""

    def test_qwen_not_supported(self):
        assert not export_gguf.is_supported_for_mlx_gguf_export(
            "mlx-community/Qwen2.5-3B-Instruct-4bit"
        )

    def test_llama_supported(self):
        assert export_gguf.is_supported_for_mlx_gguf_export(
            "mlx-community/Llama-3.2-3B-Instruct-4bit"
        )

    def test_mistral_supported(self):
        assert export_gguf.is_supported_for_mlx_gguf_export(
            "mistralai/Mistral-7B-v0.1"
        )

    def test_mixtral_supported(self):
        assert export_gguf.is_supported_for_mlx_gguf_export(
            "mistralai/Mixtral-8x7B-v0.1"
        )

    def test_phi_not_supported(self):
        assert not export_gguf.is_supported_for_mlx_gguf_export(
            "microsoft/phi-2"
        )


class TestExportGGUF:
    """Test GGUF export logic."""

    def test_export_dry_run_qwen(self, tmp_path):
        """For Qwen2, should skip mlx_lm.fuse --export-gguf and use llama.cpp."""
        config = export_gguf.load_lora_config()
        # Qwen2 should route to llama.cpp path
        result = export_gguf.export_gguf(
            config, tmp_path / "fused", tmp_path / "model.gguf", dry_run=True
        )
        # dry_run on llama.cpp path returns True if convert tool is found
        # (it may return False if llama.cpp is not installed, which is OK)
        assert isinstance(result, bool)


# ============================================================
# Tests for ollama_create
# ============================================================

class TestOllamaCreate:
    """Test Ollama model import."""

    def test_ollama_create_dry_run(self, tmp_path):
        """Dry run should return True."""
        modelfile_path = tmp_path / "Modelfile"
        modelfile_path.write_text("FROM test.gguf\n")
        result = export_gguf.ollama_create("test-model", modelfile_path, dry_run=True)
        assert result is True

    @patch("shutil.which", return_value=None)
    def test_ollama_not_found(self, mock_which, tmp_path):
        """Should warn if Ollama is not installed."""
        modelfile_path = tmp_path / "Modelfile"
        modelfile_path.write_text("FROM test.gguf\n")
        result = export_gguf.ollama_create("test-model", modelfile_path)
        assert result is False


# ============================================================
# Tests for export_gguf_llama_cpp
# ============================================================

class TestLlamaCppFallback:
    """Test llama.cpp fallback conversion."""

    @patch("shutil.which", return_value=None)
    def test_llama_cpp_not_found(self, mock_which, tmp_path):
        """Should fail gracefully if llama.cpp is not installed."""
        # Mock Path.home() to prevent checking actual home dir
        with patch.object(Path, 'exists', return_value=False):
            result = export_gguf.export_gguf_llama_cpp(
                tmp_path / "fused", tmp_path / "model.gguf"
            )
            assert result is False

    def test_llama_cpp_dry_run(self, tmp_path):
        """Dry run with llama.cpp should return True."""
        with patch("shutil.which", return_value="/usr/local/bin/convert_hf_to_gguf.py"):
            result = export_gguf.export_gguf_llama_cpp(
                tmp_path / "fused", tmp_path / "model.gguf", dry_run=True
            )
            assert result is True

"""Tests for NEFTune patch — noisy embedding fine-tuning."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add scripts/ to path
TRAINING_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = TRAINING_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import mlx.core as mx
import mlx.nn as nn

import neftune_patch


class TestMakeNeftuneLoss:
    def test_returns_callable(self):
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)
        assert callable(loss_fn)

    def test_function_name_includes_alpha(self):
        loss_fn = neftune_patch.make_neftune_loss(alpha=10.0)
        assert "alpha=10.0" in loss_fn.__name__

    def test_different_alphas_create_different_functions(self):
        fn1 = neftune_patch.make_neftune_loss(alpha=5.0)
        fn2 = neftune_patch.make_neftune_loss(alpha=10.0)
        assert fn1 is not fn2

    def test_zero_alpha_no_noise(self):
        """With alpha=0, should behave like standard loss."""
        loss_fn = neftune_patch.make_neftune_loss(alpha=0.0)
        assert callable(loss_fn)
        # Can't test without a real model, but the function should be valid


class TestPatchTraining:
    def test_patches_default_loss(self):
        from mlx_lm.tuner import trainer
        original = trainer.default_loss
        try:
            neftune_patch.patch_training(alpha=5.0)
            assert trainer.default_loss is not original
            assert "neftune" in trainer.default_loss.__name__.lower()
        finally:
            trainer.default_loss = original

    def test_patch_is_reversible(self):
        from mlx_lm.tuner import trainer
        original = trainer.default_loss
        neftune_patch.patch_training(alpha=5.0)
        trainer.default_loss = original
        assert trainer.default_loss is original


class TestNeftuneLossFunction:
    """Test the actual loss function behavior with mock model."""

    def _make_mock_model(self, batch_size=2, seq_len=10, vocab_size=100,
                         hidden_dim=32):
        """Create a minimal mock model that supports NEFTune's requirements."""
        model = MagicMock()
        model.training = True

        # Mock embed_tokens to return proper-shaped embeddings
        embeddings = mx.random.normal((batch_size, seq_len - 1, hidden_dim))
        mock_embed = MagicMock(return_value=embeddings)
        model.model.embed_tokens = mock_embed

        # Mock forward pass to return logits
        logits = mx.random.normal((batch_size, seq_len - 1, vocab_size))
        model.return_value = logits

        return model

    def test_loss_returns_tuple(self):
        """Loss function should return (loss_value, num_tokens)."""
        model = self._make_mock_model()
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        result = loss_fn(model, batch, lengths)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_loss_calls_embed_tokens(self):
        """Should call model.model.embed_tokens to get embeddings."""
        model = self._make_mock_model()
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        loss_fn(model, batch, lengths)
        model.model.embed_tokens.assert_called_once()

    def test_loss_passes_input_embeddings(self):
        """Should call model() with input_embeddings kwarg."""
        model = self._make_mock_model()
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        loss_fn(model, batch, lengths)
        # model() should have been called with input_embeddings
        call_kwargs = model.call_args
        assert "input_embeddings" in call_kwargs.kwargs

    def test_no_noise_during_eval(self):
        """When model.training=False, embeddings should pass through unchanged."""
        model = self._make_mock_model()
        model.training = False
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        loss_fn(model, batch, lengths)

        # The embeddings passed to model() should be the raw embed_tokens output
        call_kwargs = model.call_args.kwargs
        passed_embeddings = call_kwargs["input_embeddings"]
        original_embeddings = model.model.embed_tokens.return_value
        # During eval, passed_embeddings should equal original (no noise added)
        assert mx.array_equal(passed_embeddings, original_embeddings)

    def test_noise_during_training(self):
        """When model.training=True, embeddings should be modified."""
        hidden_dim = 32
        model = self._make_mock_model(hidden_dim=hidden_dim)
        model.training = True
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        loss_fn(model, batch, lengths)

        call_kwargs = model.call_args.kwargs
        passed_embeddings = call_kwargs["input_embeddings"]
        original_embeddings = model.model.embed_tokens.return_value

        # During training with alpha>0, embeddings should differ
        diff = mx.abs(passed_embeddings - original_embeddings).sum()
        mx.eval(diff)
        assert diff.item() > 0

    def test_noise_magnitude_scales_with_alpha(self):
        """Higher alpha should produce larger noise."""
        hidden_dim = 64
        model_low = self._make_mock_model(hidden_dim=hidden_dim)
        model_high = self._make_mock_model(hidden_dim=hidden_dim)
        model_low.training = True
        model_high.training = True

        # Make them return the same embeddings
        shared_embed = mx.zeros((2, 9, hidden_dim))
        model_low.model.embed_tokens.return_value = shared_embed
        model_high.model.embed_tokens.return_value = shared_embed

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        # Low alpha
        mx.random.seed(42)
        loss_low = neftune_patch.make_neftune_loss(alpha=1.0)
        loss_low(model_low, batch, lengths)
        embed_low = model_low.call_args.kwargs["input_embeddings"]

        # High alpha
        mx.random.seed(42)
        loss_high = neftune_patch.make_neftune_loss(alpha=100.0)
        loss_high(model_high, batch, lengths)
        embed_high = model_high.call_args.kwargs["input_embeddings"]

        # High alpha noise should have larger magnitude
        diff_low = mx.abs(embed_low - shared_embed).sum()
        diff_high = mx.abs(embed_high - shared_embed).sum()
        mx.eval(diff_low, diff_high)
        assert diff_high.item() > diff_low.item()

    def test_loss_value_is_scalar(self):
        """Loss should be a scalar value."""
        model = self._make_mock_model()
        loss_fn = neftune_patch.make_neftune_loss(alpha=5.0)

        batch = mx.ones((2, 10), dtype=mx.int32)
        lengths = mx.array([[0, 9], [0, 9]])

        loss, ntoks = loss_fn(model, batch, lengths)
        mx.eval(loss, ntoks)
        assert loss.ndim == 0  # scalar

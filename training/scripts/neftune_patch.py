#!/usr/bin/env python3
"""NEFTune (Noisy Embedding Fine-Tuning) patch for mlx-lm.

Implements NEFTune from the ICLR 2024 paper:
"NEFTune: Noisy Embeddings Improve Instruction Finetuning"

NEFTune adds uniform noise to embedding vectors during training, controlled
by a single hyperparameter (alpha). Key result: models show HIGHER training
loss but LOWER validation loss — exactly the overfitting cure needed for
small datasets.

This module provides:
1. A `neftune_loss` function that replaces mlx-lm's `default_loss`
2. A `patch_training` function that monkey-patches mlx-lm's train() to use it
3. A `make_neftune_loss` factory for creating loss functions with custom alpha

Usage:
    from neftune_patch import make_neftune_loss, patch_training

    # Option A: Pass custom loss to train()
    loss_fn = make_neftune_loss(alpha=5.0)
    trainer.train(model, ..., loss=loss_fn)

    # Option B: Monkey-patch the trainer module
    patch_training(alpha=5.0)
    # Now any call to trainer.train() uses NEFTune by default
"""

import mlx.core as mx
import mlx.nn as nn


def make_neftune_loss(alpha: float = 5.0):
    """Create a NEFTune-augmented loss function.

    Args:
        alpha: Noise magnitude. Higher = more regularization.
               The ICLR 2024 paper tested 5-15, with 5 being conservative.

    Returns:
        A loss function compatible with mlx-lm's trainer.train().
    """

    def neftune_loss(model, batch, lengths):
        """Cross-entropy loss with NEFTune noise injection.

        During training, adds uniform noise to token embeddings:
            noise ~ U(-1, 1) * alpha / sqrt(seq_len * hidden_dim)

        This is applied BEFORE the rest of the forward pass, so the
        noise propagates through all transformer layers.
        """
        inputs = batch[:, :-1]
        targets = batch[:, 1:]

        # Get embeddings from the model's embedding layer
        # Qwen2 architecture: model.model.embed_tokens
        embed_layer = model.model.embed_tokens
        embeddings = embed_layer(inputs)

        # Add NEFTune noise during training
        if model.training and alpha > 0:
            seq_len = embeddings.shape[1]
            hidden_dim = embeddings.shape[2]
            mag = alpha / (seq_len * hidden_dim) ** 0.5
            noise = mx.random.uniform(
                low=-1.0, high=1.0, shape=embeddings.shape
            ) * mag
            embeddings = embeddings + noise.astype(embeddings.dtype)

        # Forward pass with noisy embeddings (bypassing embed_tokens)
        logits = model(inputs, input_embeddings=embeddings)

        # Standard masked cross-entropy loss
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])

        ce = nn.losses.cross_entropy(logits, targets) * mask
        ntoks = mask.sum()
        ce = ce.astype(mx.float32).sum() / ntoks

        return ce, ntoks

    # Preserve function name for debugging
    neftune_loss.__name__ = f"neftune_loss(alpha={alpha})"
    neftune_loss.__qualname__ = neftune_loss.__name__

    return neftune_loss


def patch_training(alpha: float = 5.0):
    """Monkey-patch mlx-lm's trainer to use NEFTune by default.

    This replaces the `default_loss` function in mlx_lm.tuner.trainer
    so that any subsequent call to trainer.train() automatically uses
    NEFTune noise injection.

    Args:
        alpha: NEFTune noise magnitude.
    """
    from mlx_lm.tuner import trainer
    loss_fn = make_neftune_loss(alpha)
    trainer.default_loss = loss_fn
    print(f"[NEFTune] Patched trainer.default_loss with alpha={alpha}")

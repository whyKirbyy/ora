# QLoRA Overfitting Prevention: Research Report

**Context:** Qwen2.5-3B-Instruct, 4-bit QLoRA via mlx-lm, ~1000 examples, LoRA rank 8 / scale 2.0 / dropout 0.1, effective batch 8, cosine LR, 3 epochs (681 iters). Overfitting at ~iter 450. Best val loss = 0.144.

---

## Executive Summary

Your overfitting at iteration 450/681 (66% through training) is a textbook case: the model has enough capacity and sees the data enough times to memorize it. The good news is that your best val loss (0.144) indicates the model *is* learning the task well before overfitting kicks in. The primary interventions, in priority order, are:

1. **Stop training earlier** (use checkpoint at iter ~450)
2. **Reduce epochs from 3 to 1.5-2** (or implement proper early stopping with patience)
3. **Reduce LoRA rank from 8 to 4** and reduce scale proportionally
4. **Increase regularization** (weight decay, dropout)
5. **Add data augmentation** (paraphrased variants of instructions)
6. **Add NEFTune** noise to embeddings
7. **Mix in general-purpose data** (10-15% of batch) to prevent catastrophic forgetting

---

## 1. Early Stopping & Epoch Reduction

### Priority: CRITICAL — Try First

**Evidence:**
- Research consistently shows 1-3 epochs is the recommended range for instruction fine-tuning with LoRA. For ~1000 examples, you are at the upper end.
- With 1000 examples and effective batch size 8, one epoch = ~125 iterations. Three epochs = ~375 gradient updates seeing each example 3 times.
- Your val loss starts rising at iter 450, meaning the model has seen each example ~3.6 times by then (450 × 8 / 1000). The model has already extracted the learnable signal.
- The Unsloth and HuggingFace practical guides recommend that for SFT datasets under 5000 examples, 1-2 epochs is typically sufficient with LoRA, since LoRA already leverages the base model's pre-trained knowledge.

**Mechanism:**
Overfitting in LoRA fine-tuning on small datasets is primarily driven by repeated exposure to the same examples. Unlike pre-training, where the model sees billions of diverse tokens, fine-tuning on 1000 examples means the model quickly memorizes the exact patterns rather than learning generalizable representations.

**Concrete Recommendations:**
- **Immediate fix:** Use your checkpoint from iter ~450 (best val loss). This is your best model.
- **Reduce to 2 epochs** (~450 iters total) as baseline.
- **Implement early stopping** with patience of 50-100 iterations: stop when val loss hasn't improved for that window.
- **Save checkpoints every 25-50 iterations** so you can select the best one post-hoc.
- Consider **1.5 epochs** with eval every 25 steps as the sweet spot for your dataset size.

**Applies to your situation:** YES — this is the single highest-impact change.

---

## 2. LoRA Rank Reduction (8 → 4)

### Priority: HIGH — Try Second

**Evidence:**
- The original LoRA paper (Hu et al., 2021) showed that rank 4 is often sufficient for task adaptation, and that performance gains from increasing rank diminish rapidly.
- Sebastian Raschka's experiments confirm that for tasks closely aligned with the base model's pre-training (like structured JSON generation from a chat-tuned model), ranks of 4-8 are in the optimal zone.
- Higher rank = more trainable parameters = more capacity to memorize. Rank 8 gives you 2× the adapter parameters of rank 4.
- Multiple sources confirm: for datasets with small variations from what the base model already knows, rank 4-12 is sufficient. Since Qwen2.5-3B-Instruct already understands conversation, tool calling patterns, and JSON, you need minimal adaptation capacity.

**Mechanism:**
Reducing rank constrains the rank of the update matrices ΔW = BA, limiting the degrees of freedom available for memorizing training examples. This acts as an implicit regularizer.

**Your current setup analysis:**
- Rank 8, scale (alpha) 2.0: The effective scaling is `alpha/rank = 2.0/8 = 0.25`. This means each LoRA update is scaled down to 25% of its raw magnitude.
- If you reduce rank to 4, keep `alpha/rank` constant: set alpha = 1.0 (so `1.0/4 = 0.25`).
- Alternatively, for *more* regularization, keep alpha at 2.0 with rank 4: `2.0/4 = 0.5` — this *increases* the update magnitude, which is the wrong direction. So reduce alpha proportionally.

**Concrete Recommendations:**
- **Try rank 4, scale 1.0** (maintains the same effective scaling ratio of 0.25)
- **Also try rank 4, scale 0.5** (effective ratio 0.125 — more conservative, better for preventing overfitting)
- If rank 4 underfits (val loss doesn't decrease enough in epoch 1), go back to rank 8 and rely on other regularization techniques instead.

**Applies to your situation:** YES — your task (structured JSON from a chat model) is well-aligned with the base model's capabilities, suggesting lower rank is sufficient.

---

## 3. Weight Decay

### Priority: HIGH — Try Second (alongside rank reduction)

**Evidence:**
- Weight decay (L2 regularization) is one of the most well-established regularization techniques. It penalizes large weights, forcing the model to find simpler solutions.
- For LoRA fine-tuning, weight decay values of 0.01-0.1 are commonly recommended. The default in many frameworks is 0.0 or 0.01.
- Research on LLM fine-tuning shows that weight decay improves model "plasticity" — the ability to adapt to new tasks without losing general capabilities.
- AdamW (the standard optimizer for LoRA) decouples weight decay from the gradient update, making it more effective than L2 regularization in Adam.

**Mechanism:**
Weight decay adds a penalty term `λ * ||w||²` to the loss, which shrinks weights toward zero each step. For LoRA matrices, this prevents the adapter from developing large, specialized weights that overfit to training patterns.

**Concrete Recommendations:**
- **Set weight decay to 0.01** as a starting point (if currently 0.0).
- **Try 0.05** if overfitting persists.
- **Do not exceed 0.1** — too much weight decay will prevent the LoRA adapters from learning the task at all.
- Note: In mlx-lm, check if weight decay is a configurable parameter in the training arguments. If using AdamW, it should be available.

**Applies to your situation:** YES — low risk, easy to implement.

---

## 4. Dropout Tuning

### Priority: MEDIUM — Fine-tune

**Evidence:**
- You currently have dropout at 0.1, which is a reasonable starting point but may be insufficient for a 1000-example dataset.
- Dropout in LoRA randomly zeros out a fraction of the low-rank activations during training, forcing the adapter to learn redundant/distributed representations.
- Practical guides from Unsloth and HuggingFace suggest LoRA dropout values of 0.05-0.2 for fine-tuning, with 0.1 being a common default.
- For very small datasets (<2000 examples), slightly higher dropout (0.15-0.2) can be beneficial.

**Mechanism:**
During each forward pass, each element of the LoRA adapter output has a probability `p` of being set to zero. This prevents co-adaptation of features in the adapter matrices and acts as an ensemble of exponentially many sub-networks.

**Concrete Recommendations:**
- **Increase from 0.1 to 0.15** as a moderate step.
- **Try 0.2** if overfitting persists after other changes.
- **Do not exceed 0.3** — excessive dropout will prevent convergence.
- Combined with rank reduction (rank 4 + dropout 0.15), this provides strong regularization.

**Applies to your situation:** YES — marginal improvement expected since you're already at 0.1, but worth trying at 0.15-0.2.

---

## 5. NEFTune (Noisy Embedding Fine-Tuning)

### Priority: HIGH — Strong Evidence for Small Datasets

**Evidence:**
- **ICLR 2024 paper** (Jain et al.): NEFTune adds uniform random noise to the input token embeddings during training. On LLaMA-2-7B fine-tuned on the Alpaca dataset (~52K examples), it improved AlpacaEval win rate from 29.79% to 64.69%.
- Consistent 8-10 percentage point improvements across Evol-Instruct, ShareGPT, and OpenPlatypus datasets.
- **Zero computational overhead** — it's literally adding random noise to embeddings, which takes negligible time.
- Maintains or slightly improves factual accuracy on benchmarks (MMLU, ARC).
- The technique works by preventing the model from memorizing the exact embedding patterns of training examples, forcing it to rely on higher-level semantic features.
- Studies in clinical domains (Christophe et al., 2024) confirmed benefits for domain-specific fine-tuning with limited data.

**Mechanism:**
At each training step, uniform noise scaled by `α / √(L*d)` is added to the token embeddings, where L is sequence length, d is embedding dimension, and α is a tunable noise magnitude (typically 5-15). This acts as a regularizer by:
1. Preventing the model from memorizing exact token patterns
2. Encouraging reliance on pre-trained knowledge
3. Smoothing the loss landscape

**Concrete Recommendations:**
- **Implement NEFTune with α = 5** as a starting point.
- **Try α = 10** if the effect is insufficient.
- **Range to explore: 5-15** (the original paper found this range works across models).
- **Implementation note for mlx-lm:** NEFTune is not natively supported in mlx-lm's LoRA training. You would need to modify the training loop to add noise to the embedding layer output. The modification is small:
  ```python
  # After getting embeddings from the model
  if training:
      embed_dim = embeddings.shape[-1]
      seq_len = embeddings.shape[-2]  
      noise = mx.random.uniform(-1, 1, embeddings.shape)
      noise = noise * (alpha / (seq_len * embed_dim) ** 0.5)
      embeddings = embeddings + noise
  ```
- In HuggingFace TRL, it's a single parameter: `neftune_noise_alpha=5`.

**Applies to your situation:** YES — this is one of the most evidence-backed techniques for small-dataset fine-tuning. The only barrier is implementation in mlx-lm.

---

## 6. Learning Rate Schedule Optimization

### Priority: MEDIUM — Tune Alongside Other Changes

**Evidence:**
- Cosine LR schedule (which you're already using) is the most recommended schedule for LoRA fine-tuning.
- The key question for small datasets is the **peak learning rate** and **warmup proportion**.
- LoRA typically uses learning rates ~10× higher than full fine-tuning. Common range: 1e-5 to 2e-4.
- For mlx-lm with QLoRA on small models, suggested LR is around 1e-4 for small models, 1e-5 for large models, and 2e-5 for quantized models.
- **Critical insight:** If your LR is too high, the model will memorize faster and overfit sooner. A lower LR with fewer epochs often produces better generalization than a high LR with early stopping.

**Mechanism:**
- Cosine schedule smoothly decays the LR from peak to ~0, spending more time at lower LR values.
- Warmup (5-10% of steps) prevents early instability.
- Lower peak LR → slower memorization → later onset of overfitting → more time for generalization.

**Concrete Recommendations:**
- **If currently at 1e-4:** Try reducing to 5e-5.
- **If currently at 2e-4:** Reduce to 1e-4 or 5e-5.
- **Warmup:** Use 5-10% of total steps (e.g., 30-45 steps for a 450-step run).
- **Minimum LR:** Set to 10% of peak (e.g., 5e-6 if peak is 5e-5).
- **Experiment with linear decay** as an alternative — some practitioners report it works equally well for small datasets where you want more conservative updates throughout.

**Applies to your situation:** YES — you're already using cosine, which is good. The main lever is reducing the peak LR.

---

## 7. Label Smoothing

### Priority: LOW-MEDIUM — Worth Trying

**Evidence:**
- Label smoothing distributes a small probability mass (ε, typically 0.1) from the correct token to all other tokens in the vocabulary during training.
- In LLM fine-tuning, this prevents the model from becoming overconfident in its predictions, which is a symptom of overfitting.
- Research shows it improves model calibration and generalization, particularly on smaller datasets.
- However, for structured JSON output (your use case), there's a tension: you *want* the model to be confident about JSON syntax tokens (`{`, `}`, `"`, `:`, etc.). Label smoothing might slightly reduce accuracy on exact-format tokens.

**Mechanism:**
Instead of training against hard targets (probability 1.0 for the correct next token), the model trains against soft targets: `(1-ε)` for the correct token and `ε/(V-1)` for all other tokens, where V is vocabulary size. This prevents the logits from growing unbounded and acts as a regularizer.

**Concrete Recommendations:**
- **Try ε = 0.05** (conservative — less impact on JSON accuracy).
- **Try ε = 0.1** (standard value).
- **Do not exceed 0.15** for structured output tasks.
- Monitor whether JSON formatting accuracy drops — if so, reduce or remove.

**Applies to your situation:** PARTIALLY — beneficial for generalization but could conflict with precise JSON formatting requirements. Try with caution.

---

## 8. Data Augmentation for Structured JSON Fine-Tuning

### Priority: HIGH — Medium Effort, High Impact

**Evidence:**
- Data augmentation is consistently cited as one of the most effective techniques for small-dataset fine-tuning.
- For instruction-following tasks, paraphrasing the instruction/input while keeping the output identical is the safest augmentation.
- Using a larger LLM (e.g., GPT-4, Claude) to generate paraphrased variants of your training instructions can effectively 2-5× your dataset.
- **Critical for structured output:** The *output* (JSON) should remain identical — only vary the *input* phrasing.

**Techniques Specific to Your Use Case:**

1. **Instruction Paraphrasing** (safest, highest ROI):
   - Take each training example's user instruction
   - Generate 2-3 paraphrased versions using a strong LLM
   - Keep the same structured JSON output
   - Example: "Turn on the kitchen lights" → "Switch the kitchen lights on" / "Enable kitchen lighting" / "Can you turn on the lights in the kitchen?"

2. **Synonym Replacement in Instructions:**
   - Replace key nouns/verbs with synonyms
   - "Set the thermostat to 72°F" → "Adjust the temperature to 72°F"

3. **Context Variation:**
   - Add/remove pleasantries, add typos, vary formality
   - "Hey, play some jazz music" → "Play jazz" / "Could you please put on some jazz music?"

4. **Edge Case Synthesis:**
   - Use a strong LLM to generate additional edge cases
   - Ambiguous commands, multi-step commands, commands with constraints

5. **Category Balancing:**
   - Ensure augmentation is proportional across your 4 categories
   - If one category has fewer examples, augment it more

**Concrete Recommendations:**
- **Target: expand from 1000 to 2500-3000 examples** through paraphrasing.
- Use Claude or GPT-4 to generate 2 paraphrased variants per training example.
- **Validate** that the output JSON remains correct for each paraphrased instruction.
- **Deduplicate** to remove near-identical augmented examples.
- Re-train with the augmented dataset at 1-2 epochs.

**Applies to your situation:** YES — this is one of the highest-impact changes, though it requires more effort than hyperparameter tuning.

---

## 9. General Data Replay (Anti-Catastrophic-Forgetting)

### Priority: MEDIUM — Important for Production Quality

**Evidence:**
- Recent research (2024) confirms that LoRA fine-tuning alone does NOT prevent catastrophic forgetting in all cases, contrary to earlier assumptions.
- Even with LoRA, the model can lose general capabilities (instruction following quality, reasoning, safety) when fine-tuned on narrow task data.
- **Replay mixing** — including 10-15% of general-purpose conversation/instruction data in each training batch — is the most effective and simplest countermeasure.
- I-LoRA (Interpolation-based LoRA) and FOREVER (forgetting curve replay) are advanced methods, but simple replay is effective for most use cases.
- GeRe framework shows that even a small fixed set of pre-training-style samples can preserve general knowledge.

**Mechanism:**
By mixing general-purpose examples (e.g., from OpenAssistant, Alpaca, or general chat data) into each batch, the model continues to see diverse language patterns alongside your specialized training data. This prevents the adapter weights from drifting too far from what preserves general model capabilities.

**Concrete Recommendations:**
- **Mix 10-15% general instruction-following data** into your training batches.
  - For 1000 task examples, add 100-150 general examples.
  - Sources: OpenAssistant-2, Alpaca, SlimOrca (subset).
- **Format general data identically** to your training format (same chat template).
- **Sample general data randomly** each epoch so the model sees variety.
- **Evaluate general capability** after training: test the model on unrelated instructions to verify it still responds coherently.
- **Note:** This also acts as regularization — the model can't just memorize your task data if it also needs to maintain performance on diverse data.

**Applies to your situation:** YES — especially important since this is a voice assistant that needs to handle both structured JSON output AND natural conversation.

---

## 10. Alpha/Scale Reduction

### Priority: MEDIUM — Easy to Try

**Evidence:**
- Your current setup: rank 8, scale (alpha) 2.0. Effective ratio: `alpha/rank = 0.25`.
- Research shows that the `alpha/rank` ratio controls how aggressively the LoRA adapter modifies the base model.
- Sebastian Raschka and others note that for overfitting scenarios, reducing alpha (while keeping rank fixed) reduces the magnitude of LoRA updates, forcing the model to stay closer to the base model's weights.
- rsLoRA (Rank-Stabilized LoRA) suggests alpha should scale with `√rank` rather than linearly, especially at higher ranks.

**Concrete Recommendations:**
- **Try scale (alpha) = 1.0** with rank 8: effective ratio 0.125 (half current influence).
- **Or scale = 0.5** with rank 4: effective ratio 0.125 (same as above, with fewer parameters).
- This makes fine-tuning more conservative — the model retains more of its base behavior.

**Applies to your situation:** YES — easy one-line change.

---

## 11. Increased Effective Batch Size

### Priority: LOW — Minor Impact

**Evidence:**
- Larger batch sizes provide more stable gradient estimates, which can reduce overfitting by smoothing out noise from individual examples.
- However, for small datasets, increasing batch size reduces the number of gradient updates per epoch, which can limit learning.
- You're already at effective batch 8, which is reasonable for 1000 examples.

**Concrete Recommendations:**
- **Try effective batch 16** (via gradient accumulation) — this halves the number of updates per epoch.
- Combine with a slightly higher learning rate (since larger batches can tolerate higher LR).
- This gives ~63 updates per epoch, which may be too few. Monitor carefully.

**Applies to your situation:** MARGINALLY — your current batch size of 8 is already reasonable.

---

## Priority-Ranked Action Plan

| Priority | Technique | Effort | Expected Impact | Configuration |
|----------|-----------|--------|-----------------|---------------|
| 1 | Early stopping / use iter 450 checkpoint | None | **Critical** | Already have the checkpoint |
| 2 | Reduce to 1.5-2 epochs | Trivial | **High** | `--num-epochs 2` or `--iters 450` |
| 3 | Reduce rank 8→4, scale 2.0→1.0 | Trivial | **High** | `--rank 4 --scale 1.0` |
| 4 | Add weight decay 0.01-0.05 | Trivial | **Medium-High** | `--weight-decay 0.01` |
| 5 | NEFTune (noise alpha 5-10) | Medium | **High** | Requires code modification to mlx-lm |
| 6 | Data augmentation (→2500 examples) | High | **Very High** | Generate paraphrased instructions |
| 7 | Increase dropout 0.1→0.15 | Trivial | **Medium** | `--dropout 0.15` |
| 8 | Reduce peak learning rate | Trivial | **Medium** | Halve current LR |
| 9 | General data replay (10-15%) | Medium | **Medium** | Mix in general instruction data |
| 10 | Label smoothing 0.05 | Low | **Low-Medium** | If supported by mlx-lm |
| 11 | Reduce alpha/scale | Trivial | **Medium** | `--scale 1.0` or `--scale 0.5` |

---

## Recommended First Experiment

Combine the low-effort, high-impact changes in a single run:

```
# Baseline improvement run
rank: 4
scale: 1.0          # maintains alpha/rank = 0.25
dropout: 0.15
weight_decay: 0.01
epochs: 2            # ~450 iters, matching your observed optimal point
lr: [halve your current peak LR]
lr_schedule: cosine
warmup_steps: 30     # ~7% of 450 iters
eval_every: 25       # save checkpoints frequently
```

If this still overfits, add:
- NEFTune (requires code modification)
- Data augmentation (requires data work)
- General data replay

---

## Key Takeaways

1. **3 epochs is too many for 1000 examples with LoRA.** The research consensus is 1-2 epochs for datasets under 5000 examples. Your overfitting at iter 450 (~2.4 epochs) confirms this.

2. **Rank 8 is likely overkill** for your task. Qwen2.5-3B-Instruct already understands JSON, tool calling, and conversation. You need minimal adaptation — rank 4 should suffice.

3. **NEFTune is the most underutilized technique** with the strongest evidence for small-dataset scenarios. The implementation cost is a minor code change.

4. **Data augmentation has the highest ceiling** but requires the most effort. Paraphrasing instructions while keeping JSON outputs fixed is the safest approach for your use case.

5. **General data replay is important for production** since your model needs to handle both structured and unstructured outputs. Don't neglect this for a voice assistant.

6. **Your train loss of 0.03-0.04 is a red flag** — it indicates the model has essentially memorized the training data. A healthy train loss for a 1000-example LoRA run should plateau around 0.1-0.3.

---

## References

- Hu et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685.
- Jain et al. (2024). "NEFTune: Noisy Embeddings Improve Instruction Finetuning." ICLR 2024.
- Raschka, S. (2024). "Practical Tips for Finetuning LLMs Using LoRA." sebastianraschka.com.
- Biderman et al. (2024). "LoRA Learns Less and Forgets Less." arXiv:2405.09673.
- Kalajdzievski, D. (2023). "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA" (rsLoRA). arXiv:2312.03732.
- Christophe et al. (2024). "NEFTune for clinical domain fine-tuning."
- Apple MLX team. (2024). mlx-lm documentation. github.com/ml-explore/mlx-examples.

# Rejection Sampling Fine-Tuning (RFT): Research Report

## For: Voice Assistant (Qwen 2.5 3B, QLoRA, mlx-lm) — Addressing 41 Failure Cases

---

## 1. What is RFT? Key Papers

**Rejection Sampling Fine-Tuning (RFT)** is a technique where:
1. You take prompts the model struggles with
2. Generate N candidate completions per prompt (temperature > 0)
3. Filter to keep only correct/validated completions
4. Use these as additional SFT training data

### Foundational Papers

| Paper | arXiv | Key Contribution |
|-------|-------|-----------------|
| **"Scaling Relationship on Learning Mathematical Reasoning with LLMs"** (Yuan et al., 2023) | 2308.01825 | Coined "RFT" — showed LLaMA-7B went from 35.9% → 49.3% on GSM8K using self-generated correct reasoning paths |
| **"STaR: Self-Taught Reasoner"** (Zelikman et al., 2022) | 2203.14465 | Iterative self-improvement: generate rationales → filter correct ones → fine-tune → repeat |
| **"V-STaR: Training Verifiers for Self-Taught Reasoners"** (2024) | 2402.06457 | Extends STaR by training a DPO-based verifier on both correct AND incorrect solutions to select the best at inference |
| **"A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce"** (2025) | 2504.11343 | Introduces RAFT (Reward-ranked Fine-tuning) — shows simple rejection sampling is competitive with GRPO and PPO |
| **"LLaMA 2: Open Foundation and Fine-Tuned Chat Models"** (Touvron et al., 2023) | 2307.09288 | Meta used rejection sampling as a core RLHF component for the 70B model |
| **"RS-DPO: Hybrid Rejection Sampling and DPO"** (2024) | ACL Anthology | Combines RS-generated preference pairs with DPO training |

---

## 2. RFT vs DPO: When Is Each Better?

### RFT is better when:
- **You have a verifiable correctness signal** (structured output, JSON validation, tool call schema, unit tests). Your voice assistant scenario with structural + Claude judge validation fits perfectly.
- **You want to stay in the SFT paradigm** — no new training infrastructure needed. You already have a QLoRA SFT pipeline.
- **The model is "close" to correct** — it occasionally produces correct outputs among N samples. For a 3B model with 41 failures, this is likely the case.
- **You want simplicity** — RFT requires no reward model, no preference pairs, no DPO-specific hyperparameter tuning (β, reference model management).
- **You're working with small models** — the RAFT paper (2504.11343) showed that on LLaMA-3.2-3B-Instruct, simple rejection sampling achieved 49.9% avg accuracy on math, competitive with GRPO's 53.9%.

### DPO is better when:
- **You need to suppress specific bad behaviors** — DPO explicitly teaches the model "this is wrong, prefer this instead." Useful when the model has systematic failure modes.
- **Quality is subjective** — preference pairs are ideal for tone, style, verbosity (not your case — you have objective correctness criteria).
- **You have ample preference data** — DPO needs well-constructed chosen/rejected pairs. Poorly constructed pairs can degrade performance.
- **The model rarely produces correct outputs** — if pass@N is near zero, DPO with hand-written correct examples may be the only option.

### Key insight from the literature:
> The RAFT paper (2504.11343) found that GRPO's effectiveness comes largely from **discarding prompts where all samples are wrong**, not from complex reward normalization. This suggests that the simple act of filtering for correct samples (which is exactly what RFT does) captures most of the benefit.

---

## 3. RFT for Structured Output Tasks (JSON, Tool Calling)

RFT is **particularly well-suited** for structured output and tool calling because:

1. **Verification is deterministic** — You can validate JSON schema compliance, argument types, required fields, and function signatures programmatically. No ambiguous reward signal.

2. **Binary correctness** — A JSON output either parses or it doesn't. A tool call either has the right function name + arguments or it doesn't. This makes rejection sampling filtering trivial compared to open-ended text generation.

3. **The literature supports this**: Constrained decoding methods (grammar-guided generation) can guarantee valid JSON at inference time, but they don't teach the model *which* tool to call or *what* arguments to use. RFT addresses the semantic correctness that constrained decoding cannot.

4. **Practical pipeline for your voice assistant**:
   ```
   For each of 41 failure inputs:
     1. Generate N=20 completions (temp=0.7-1.0)
     2. Parse each completion for valid JSON/tool call structure
     3. Check argument correctness against expected schema
     4. Run Claude judge for semantic correctness
     5. Keep completions that pass ALL checks
     6. Add to training set
   ```

### Combined strategy with constrained decoding:
- Use RFT to improve the model's *intent* (choosing the right tool, right arguments)
- Optionally use constrained decoding (outlines, lm-format-enforcer) at inference for *structural* guarantees

---

## 4. What If All N Samples Are Wrong? (Zero Pass Rate)

This is the critical edge case. Research suggests a tiered fallback strategy:

### Tier 1: Increase N and adjust temperature
- If N=20 yields 0 correct, try N=50-100 with varied temperatures (0.5, 0.8, 1.0, 1.2)
- Higher temperature increases diversity; you may find one correct output in the tail of the distribution

### Tier 2: Rationalization (from STaR)
- The STaR paper (2203.14465) introduced "rationalization": provide the model with the **correct answer** and ask it to generate a reasoning path that leads to it
- Adapted for your case: give the model the expected JSON output and ask it to produce a completion that arrives at that output
- This creates synthetic-but-model-native training data

### Tier 3: Hand-write the gold example
- For inputs where the model fundamentally cannot produce correct output, hand-craft the correct completion
- This is standard SFT — you're adding a new training example manually
- With 41 failure cases, even if 30% have zero pass rate, that's ~12 hand-written examples — very manageable

### Tier 4: Use a stronger model as a teacher
- Generate correct completions using a larger model (e.g., Qwen-72B, Claude) for the zero-pass-rate inputs
- Fine-tune on these teacher-generated examples (knowledge distillation)
- This is a well-established pattern (used in Alpaca, Vicuna, etc.)

### Tier 5: Use DPO/ORPO for the hardest cases
- If the model consistently produces the same wrong output, create DPO pairs:
  - **Chosen**: hand-written or teacher-generated correct output
  - **Rejected**: the model's actual wrong output
- Apply DPO specifically for these cases while using RFT for the rest

### The RAFT paper's insight:
> RAFT filters out prompts where ALL samples are incorrect. The Reinforce-Rej variant also filters prompts where ALL samples are correct (already solved). The sweet spot is prompts where the model sometimes gets it right — these provide the most learning signal.

---

## 5. How Many Samples Per Input?

### From the literature:

| Source | N Used | Context |
|--------|--------|---------|
| RFT paper (2308.01825) | 100 | Mathematical reasoning, LLaMA-7B/13B |
| LLaMA 2 (Meta) | K (not disclosed, but "multiple") | RLHF rejection sampling, 70B |
| RAFT paper (2504.11343) | Not fixed; iterative | Competitive at modest N |
| Practical recommendations | 10-50 | Task-dependent |
| Multi-LLM repeated sampling study | 16 | Analysis benchmark |

### Recommendation for your 41 failure cases:

**Start with N=20, scale up selectively.**

Rationale:
- 41 inputs × 20 samples = 820 generations. On a 3B model with mlx-lm, this takes minutes, not hours.
- If pass@20 > 0 for most inputs, you're done.
- For inputs with pass@20 = 0, scale to N=50-100.
- Diminishing returns above N=100 for a 3B model — the model's distribution is narrower than larger models.

### Temperature guidance:
- **temp=0.7**: Good default. Enough diversity without nonsense.
- **temp=1.0**: Use for inputs where temp=0.7 yields 0 correct samples.
- **temp=1.2-1.5**: Last resort. High diversity but also high noise. May produce structurally invalid outputs.
- **Multiple temperatures**: Generate 10 at temp=0.7 + 10 at temp=1.0 for maximum diversity.

---

## 6. Combining RFT and DPO (Hybrid RS-DPO)

This is explicitly supported in the literature and is arguably the **optimal strategy** for your case.

### RS-DPO Pipeline (from the RS-DPO paper):

```
Step 1: SFT model (your v4) generates K responses per prompt
Step 2: Score responses (structural validation + Claude judge)
Step 3: For each prompt, select:
  - CHOSEN: highest-scoring correct response
  - REJECTED: the original failure case (or lowest-scoring response)
Step 4: Train with DPO loss on these pairs
```

### Why this is powerful for your scenario:
1. **You already have the "rejected" side** — the 41 failure cases from v4 ARE your rejected examples
2. **RFT generates the "chosen" side** — the correct completions from rejection sampling
3. **No need for human preference annotation** — your validator + Claude judge IS the reward model
4. **DPO then teaches the model to prefer correct over incorrect** — stronger signal than SFT alone

### V-STaR variant (more advanced):
- Train a verifier model using DPO on (correct solution, incorrect solution) pairs
- Use this verifier at inference time to select the best output from multiple candidates
- This is overkill for 41 cases but useful if you plan iterative improvement

### Practical recommendation:

**Do both. Run RFT first, then optionally add DPO.**

```
Phase 1 (RFT — immediate):
  - Generate 20 samples per failure input
  - Filter for correct ones
  - Add to SFT dataset
  - Train v5

Phase 2 (DPO — if v5 still has failures):
  - Use v4 failures as "rejected"
  - Use v5 correct outputs (or RFT-generated correct outputs) as "chosen"  
  - Apply DPO training on top of v5
  - This becomes v6
```

---

## 7. Meta's LLaMA 2 Rejection Sampling Approach

Meta's approach in LLaMA 2 (arXiv 2307.09288) is the most prominent industrial use of rejection sampling for alignment:

### Their pipeline:
1. **Two reward models**: One for helpfulness, one for safety
2. **Generate K responses** per prompt from the latest chat model
3. **Score each response** with both reward models
4. **Select the best response** (highest reward) for each prompt
5. **Fine-tune the model** on these best-of-K responses
6. **Iterate** (V1 → V2 → V3 → V4 → V5)

### Key observations from Meta:
- Rejection sampling was **preferred over PPO for the 70B model** due to stability
- PPO was used in some iterations but rejection sampling was the primary method
- The gap between median and maximum reward scores **grew over iterations**, indicating the model was improving overall while the best samples kept getting better
- They used rejection sampling in **earlier RLHF rounds** and PPO in later rounds (for some model sizes)

### What this means for you:
- Meta validated that rejection sampling alone (without PPO/DPO) can produce production-quality alignment
- Their iterative approach (V1→V5) maps directly to your v4→v5 plan
- The approach scales down: they used it for 70B, but the principle is model-size-agnostic

---

## 8. Practical Recommendations for Your Voice Assistant

### Recommended Pipeline

```
┌─────────────────────────────────────────────┐
│           PHASE 1: RFT Data Generation      │
├─────────────────────────────────────────────┤
│                                             │
│  41 failure inputs                          │
│       │                                     │
│       ▼                                     │
│  Generate N=20 completions each             │
│  (temp=0.7, top_p=0.95)                     │
│       │                                     │
│       ▼                                     │
│  Filter: JSON valid? Schema correct?        │
│       │                                     │
│       ▼                                     │
│  Filter: Claude judge approves?             │
│       │                                     │
│       ▼                                     │
│  Categorize:                                │
│    A) pass@20 > 0  → keep best samples      │
│    B) pass@20 = 0  → escalate               │
│                                             │
│  For category B:                            │
│    - Retry with N=50, temp=1.0              │
│    - If still 0: use STaR rationalization   │
│    - If still 0: hand-write or use teacher  │
│                                             │
└─────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────┐
│        PHASE 2: Enriched SFT (v5)          │
├─────────────────────────────────────────────┤
│                                             │
│  Original v4 training data                  │
│       +                                     │
│  RFT-generated correct examples             │
│  (keep 1-3 diverse correct samples/input)   │
│       +                                     │
│  Hand-written examples (for zero-pass)      │
│                                             │
│  Train v5 with QLoRA (same setup as v4)     │
│                                             │
└─────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────┐
│    PHASE 3 (OPTIONAL): DPO Refinement       │
├─────────────────────────────────────────────┤
│                                             │
│  If v5 still has remaining failures:        │
│                                             │
│  Construct DPO pairs:                       │
│    chosen = RFT correct / hand-written      │
│    rejected = v4/v5 incorrect output        │
│                                             │
│  Train v6 with DPO on top of v5             │
│                                             │
└─────────────────────────────────────────────┘
```

### Key Parameters

| Parameter | Recommended Value | Rationale |
|-----------|-------------------|-----------|
| N (samples per input) | 20 initial, 50 fallback | Balances compute cost with coverage for 3B model |
| Temperature | 0.7 primary, 1.0 fallback | Diversity without structural degradation |
| top_p | 0.95 | Standard for diverse sampling |
| Correct samples to keep per input | 1-3 (deduplicated) | More diverse paths = better generalization (RFT paper finding) |
| Training data weighting | Upweight failure-case examples 2-3× | Ensures the model pays attention to previously-failed inputs |

### Why RFT Before DPO (Not Instead Of):

1. **RFT is strictly simpler** — no new training code, no β tuning, no reference model
2. **RFT generates data you need anyway** — even if you do DPO later, you need "chosen" examples
3. **RFT may be sufficient** — the RAFT paper shows it's competitive with RL methods
4. **DPO becomes a surgical follow-up** — only apply it to remaining failures after v5

### Expected Outcomes:

Based on the literature:
- **If pass@20 > 0 for most of the 41 inputs**: RFT alone should resolve 60-80% of failures
- **With hybrid RS-DPO**: expect 80-95% failure resolution
- **Remaining hard cases**: will likely need hand-written examples or architectural changes

### Risk Factors:
- **Overfitting on 41 examples**: mitigate by keeping the full v4 dataset in training, not just the new examples
- **Distribution shift**: RFT examples are model-generated, which can narrow the output distribution. Keep diverse human-written examples in the mix.
- **3B model capacity ceiling**: some failures may be beyond what a 3B model can learn. If pass@100 = 0 even at high temperature, consider if those inputs require a larger model.

---

## Summary Decision Matrix

| Your Scenario | Recommended Approach |
|--------------|---------------------|
| Model sometimes gets it right (pass@20 > 0) | **RFT** → add correct samples to SFT data |
| Model always gets it wrong but the task is learnable | **STaR rationalization** or **teacher distillation** → add to SFT data |
| Model has a systematic wrong pattern | **DPO** with correct vs. wrong pairs |
| All of the above mixed across 41 cases | **Hybrid**: RFT first, DPO for stragglers |

---

*Report generated from literature review, March 2026. All arXiv IDs verified at time of search.*

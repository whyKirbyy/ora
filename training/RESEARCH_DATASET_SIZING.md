# Training Dataset Sizing Research

## Context
- **Base model**: Qwen 2.5 3B Instruct (already has tool-calling support)
- **Fine-tuning method**: QLoRA via Unsloth
- **Deployment**: NVIDIA Jetson Orin Nano (8GB RAM), Q4_K_M GGUF via Ollama
- **Task**: 3 distinct JSON output formats (tool_call, device_command, conversation)
- **Data source**: GLM-4.7 synthetic generation, verified by structural validator, reviewed by Claude

---

## Key Findings from Research

### Landmark Papers

| Paper / Project | Dataset Size | Model Size | Key Result |
|---|---|---|---|
| **LIMA** (Meta, 2023) | **1,000** curated | 65B | Beat GPT-4 in 43% of evals. 52x fewer examples than Alpaca. |
| **AlpaGasus** (2023) | **9,000** (filtered from 52K) | 7B | **Outperformed full 52K Alpaca** with 82% less data |
| **DEITA** (2024) | **6,000** selected | various | Matched models trained on 60K+ |
| **Stanford Alpaca** | 52,000 synthetic | 7B | Functional but lower quality than curated approaches |
| **Phi-1** (Microsoft) | 7B tokens (filtered+synthetic) | 1.3B | 50.6% HumanEval — beat models 10x larger on 100x data |
| **Gorilla** (Berkeley) | ~1,600 API examples | 7B | Beat GPT-4 on API calling accuracy |
| **Gemma 3 1B tool-use** | **600** (200 per tier) | 1B | Functional tool calling with minimal data |
| **ToolBench** | 126K pairs | 7B | ChatGPT-comparable tool use |
| **Hermes 4** | 5M samples | 8B-70B | SOTA open-source (massive scale approach) |

### The Core Insight

**LIMA's Superficial Alignment Hypothesis**: Nearly all knowledge is acquired during pretraining. Fine-tuning's role is to teach the model the correct *format and style*, not new knowledge. Since Qwen 2.5 3B Instruct already understands JSON and has tool-calling support, we're teaching it **our specific schema and domain**, not how to produce JSON from scratch.

**AlpaGasus proved**: 9K curated > 52K unfiltered. Quality filtering alone gave a 5.7x training speedup with better results.

---

## Diminishing Returns Curve

```
Accuracy
    ^
    |         ________________________________
    |        /
    |      /    <-- Steep gains: 200-1,000
    |    /
    |   /          Diminishing returns: ~1,000-2,000
    |  /
    | /               Marginal gains: 2,000-5,000
    |/
    |________________________________________________> Examples
    0   200  500  1K   2K    5K    10K
```

| Range | Effect |
|---|---|
| < 100 | Few-shot-like. Fragile, inconsistent |
| 100-500 | Model learns format, still makes structural errors |
| **500-2,000** | **Sweet spot for structured output tasks** |
| 2,000-5,000 | Marginal gains, useful for complex multi-task |
| 5,000+ | Primarily covers rare edge cases, risk of overfitting |

---

## Recommendation for Our Setup

### Why We Need Less, Not More

1. **Qwen 2.5 3B Instruct already knows JSON and tool calling** — we're refining, not teaching from scratch
2. **Our output schemas are well-defined and constrained** — 3 distinct formats with limited valid values
3. **We'll use GBNF grammar constraints at inference** — structural validity guaranteed at decode time
4. **We have a structural verifier** — three layers of defense (training + grammar + verifier)
5. **LIMA proved 1K curated beats 52K synthetic** — our pipeline produces verified, curated data

### Target: 1,500 examples (range: 1,200-2,000)

| Category | Count | % of Total | API Calls (@20/call) | Rationale |
|---|---|---|---|---|
| **tool_calls** | 450-500 | ~30% | 23-25 | Core task, 8 tools, many param combos |
| **device_commands** | 350-400 | ~25% | 18-20 | 18 devices, constrained output space |
| **conversation** | 400-500 | ~30% | 20-25 | Highest variety, but model already strong |
| **edge_cases** | 200-250 | ~15% | 10-13 | Quality over quantity, each must be unique |
| **TOTAL** | **1,400-1,650** | 100% | **71-83** | |

### Why This Distribution

- **tool_calls (30%)**: Most structured, errors cause direct failures. Need coverage across all 8 tools, all status types, all param combinations
- **device_commands (25%)**: Well-defined output space (18 devices, known properties). Less variety needed than tools
- **conversation (30%)**: Highest natural language variation, but Qwen 2.5 already excels here. Need to teach our specific format + voice-friendly style
- **edge_cases (15%)**: Critical for robustness. Research suggests 10-20% negative/edge examples. Too many causes over-refusal

### Train/Validation Split: 90/10

| Split | Ratio | At 1,500 total |
|---|---|---|
| Training | 90% | ~1,350 |
| Validation | 10% | ~150 |

Use **stratified sampling** so each category is proportionally represented in both splits.

---

## API Call Budget

| Scenario | Examples | API Calls | Time (@ ~45s/call) |
|---|---|---|---|
| Minimum viable | 1,000 | 50 | ~40 min |
| **Recommended** | **1,500** | **75** | **~60 min** |
| Robust | 2,000 | 100 | ~80 min |
| Overkill (not recommended) | 5,000+ | 250+ | ~3+ hours |

**Estimated total: ~75 API calls over ~1 hour of generation time.**

After accounting for ~5-10% parse failures and ~5% verification rejections:
- 75 calls x 20 examples = 1,500 raw
- ~1,350 after parse failures
- ~1,280 after verification rejection
- Add ~15 extra calls as buffer = **~90 calls total target**

---

## Training Hyperparameters (from research)

| Parameter | Recommendation | Notes |
|---|---|---|
| **Epochs** | 2-3 | Monitor val loss. Stop at first sign of divergence |
| **LoRA rank (r)** | 32 | Multi-task structured output needs capacity (not 8 or 16) |
| **LoRA alpha** | 64 | Standard 2x rank |
| **LoRA dropout** | 0.05-0.1 | Regularization for small dataset |
| **Learning rate** | 2e-5 to 1e-4 | Cosine scheduler with warmup |
| **Weight decay** | 0.01 | Standard regularization |
| **Batch size** | 4-8 | With gradient accumulation on M3 Pro |
| **Target modules** | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | Standard for Qwen |
| **Quantization** | 4-bit (QLoRA) | Fits in M3 Pro 36GB during training |
| **GGUF export** | Q4_K_M | ~2GB on disk, fits in Jetson 8GB with room for KV cache |

---

## Critical Warnings

### Quality > Quantity
- **200 well-curated > 2,000 poorly prepared** (multiple sources converge)
- Every example must pass structural verification
- Deduplicate semantically (same intent, different phrasing: keep max 2-3 variants)
- Claude reviews every batch before inclusion

### Overfitting Risks
- Small datasets + LoRA = high memorization risk
- Use early stopping on validation loss
- Save checkpoints every 50-100 steps, evaluate intermediate models
- If val loss diverges after epoch 1, reduce to 1 epoch

### Synthetic Data Pitfalls
- **Teacher model (GLM-4.7) hallucinations become "ground truth"** — our verifier catches structural issues but not semantic incorrectness
- **Diversity collapse** — GLM may generate similar patterns across batches. Monitor and vary generation temperature
- **Missing the long tail** — synthetic data underrepresents rare phrasings. Consider adding hand-written examples for unusual inputs

### Multi-Format Interference
- The model may bleed fields from one JSON format into another
- Use distinct system prompts per task during training
- Consider Qwen's native tool-calling template (already has special tokens for tool calls)
- At inference, use GBNF grammar constraints per output type to prevent cross-contamination

### Inference Safety Net (3 layers)
1. **Fine-tuning** — model learns to *want* to produce correct JSON
2. **GBNF grammar** — llama.cpp/Ollama enforces structural validity at decode time
3. **Verifier** — runtime check catches semantic errors (wrong tool names, out-of-range values)

---

---

## Deep Research Update (March 2026)

### Generation Results

We generated **1,633 verified examples** (97% pass rate from 1,684 generated):

| Category | Verified | Target | Status |
|---|---|---|---|
| tool_calls | 599 | 450-500 | Over target |
| device_commands | 365 | 350-400 | In range |
| conversation | 442 | 400-500 | In range |
| edge_cases | 227 | 200-250 | In range |
| **Total** | **1,633** | **~1,500** | **Over target** |

**Duplicate analysis**: 213 duplicate `user_input` strings (13% of 1,633). After exact deduplication: ~1,420 unique examples. Semantic dedup may further reduce by 5-10%, leaving **~1,280-1,350 unique, high-quality examples**.

---

### Evidence That ~1,300-1,400 Post-Dedup Examples Is Sufficient

#### 1. Per-Tool/API Data Points (Octopus Model Research)

The **Octopus model** (on-device function calling, comparable to our use case) found:
- **100 data points per API function** = 98% accuracy
- Recommended range: **100-1,000 data points per API**
- Their full training set was 30,000 but covered thousands of APIs

**Our comparison**:
| Our Scope | Count Per | Octopus Minimum | Status |
|---|---|---|---|
| 8 tools | ~75/tool avg (599 total) | 100/API | Adequate (close to 100/tool) |
| 18 devices | ~20/device avg (365 total) | 100/API | Lower, but devices share schema |
| Conversation | 442 total | N/A | Separate system, not API-like |
| Edge cases | 227 total | N/A | Error handling, uniqueness matters |

**Assessment**: Tool_calls coverage is solid at ~75/tool. Device_commands at ~20/device is lower, BUT all devices share the same schema structure (`{device, property, value}`) — the model only needs to learn the pattern, not a separate format per device. The Octopus 100/API threshold applies to *distinct* API schemas.

#### 2. Comparable Successful Projects

| Project | Examples | Model | Task | Result |
|---|---|---|---|---|
| **LIMA** | 1,000 | 65B | General alignment | Beat GPT-4 43% of cases |
| **Gorilla** | ~1,600 | 7B | API calling | Beat GPT-4 on API accuracy |
| **FunctionGemma** | ~600 | 270M | Tool calling | 10-39% -> 90-97% accuracy |
| **Qwen 2.5 Coder FC** | 5,000 | 1.5B | Function calling | Successful (from 113K pool) |
| **xLAM-1b-fc-r** | 60,000 | 1B | Function calling (3,673 APIs) | 78.94% BFCL (beat Claude-3-Haiku) |
| **Our project** | ~1,350 | 3B | 3 JSON formats, 8 tools, 18 devices | TBD |

**Key insight**: The xLAM 60K dataset covers 3,673 APIs across 21 domains — that's ~16 examples per API. We have ~75/tool, which is 4.7x their density. LIMA's 1K examples were enough for a 65B model to beat GPT-4; we're fine-tuning a 3B model for a much more constrained task.

#### 3. The Qwen Advantage

Qwen 2.5 3B Instruct **already has tool-calling support** built in. Unlike training a base model, we're:
- **Not** teaching JSON from scratch
- **Not** teaching the concept of function calling
- **Just** teaching our specific schemas, tool names, and device vocabulary

Multiple sources confirm: when fine-tuning an already instruction-tuned model for additional tools, "a smaller, highly targeted dataset" suffices compared to training from scratch. The Qwen docs and community confirm 200-3,000 examples as the practical range.

#### 4. GBNF Grammar as Safety Net

Research confirms GBNF constrained decoding is **"orthogonal" to model training** — it acts as a strict guardrail during inference regardless of training quality. Our 3-layer defense:

1. **Fine-tuning**: Model learns to *want* correct JSON (~1,350 examples)
2. **GBNF grammar**: llama.cpp/Ollama enforces structural validity at decode time (100% JSON compliance)
3. **Runtime verifier**: Catches semantic errors (wrong tool names, out-of-range values)

This means even if the model occasionally produces slightly wrong content, the format will always be valid JSON matching our schema. Fine-tuning quality determines *content accuracy*, GBNF handles *structural correctness*.

---

### Deduplication: Critical Before Training

Research findings on duplicates:
- Duplicates **increase memorization by up to 10x** (Google research)
- Models trained on deduplicated data achieve **same or better accuracy with fewer steps**
- **13% exact duplicates** in our dataset is concerning — must be removed
- Near-dedup (semantic similarity) should also be applied with cosine threshold ~0.92-0.95
- Post-dedup diversity is more important than raw count

**Deduplication plan**:
1. **Exact dedup**: Remove identical `user_input` strings (keep first occurrence) — removes ~213 examples
2. **Semantic dedup**: Compute sentence embeddings, remove pairs with cosine similarity > 0.93 — removes ~50-100 more
3. **Estimated final count**: ~1,280-1,350 unique examples
4. This is still within our target sweet spot of 1,000-1,500

---

### Revised Hyperparameter Recommendations

Based on deeper research with our specific dataset size (~1,300 post-dedup):

| Parameter | Previous | Revised | Rationale |
|---|---|---|---|
| **LoRA rank (r)** | 32 | **16** | r=32 with ~1,300 examples = overfitting risk. r=16 is the "balanced" choice for 1K-5K examples. r=32 needs >2K diverse examples. |
| **LoRA alpha** | 64 | **32** | Keep 2x rank ratio |
| **LoRA dropout** | 0.05-0.1 | **0.1** | Lean toward higher dropout for small dataset regularization |
| **Epochs** | 2-3 | **2 (with early stopping)** | Monitor val loss. 3 epochs with 1,300 examples = very high overfitting risk. Save checkpoints every 50 steps. |
| **Learning rate** | 2e-5 to 1e-4 | **2e-4 (cosine, 10% warmup)** | Unsloth default, proven effective for QLoRA |
| **Weight decay** | 0.01 | **0.01** | Keep as is |
| **Batch size** | 4-8 | **4 + gradient_accumulation=4** | Effective batch 16, more stable gradients |
| **Train on completions only** | Not set | **YES** | Critical. Mask system/user tokens. Only compute loss on assistant response. Proven by QLoRA paper to improve structured output accuracy. |

**New additions**:
- **`train_on_responses_only`**: Use Unsloth's built-in wrapper or TRL's `completion_only_loss=True`
- **`max_seq_length`**: 2048 (matches Ora's `num_ctx`)
- **Save best checkpoint**: Use val loss to select, not final epoch
- **Warmup ratio**: 0.1 (10% of total steps)

---

### Risk Assessment

| Risk | Severity | Mitigation |
|---|---|---|
| Overfitting with r=16, 1,300 examples | Medium | Early stopping, dropout=0.1, 2 epochs max, val loss monitoring |
| Synthetic data lacks diversity | Medium | Dedup reduces it but also removes variety. Keep 2-3 variants of common phrases |
| Cross-format bleeding (tool JSON in conversation) | Medium | Distinct system prompts per category in ChatML. GBNF grammar per output type |
| Catastrophic forgetting of base capabilities | Low | QLoRA only touches adapter weights. Qwen base model frozen |
| Device commands underrepresented (~20/device) | Low-Medium | All devices share same schema. Pattern transfer across devices expected |

---

### Verdict: Our Dataset Is Sufficient

**YES, ~1,300-1,400 post-dedup examples is enough.** Evidence:

1. **Octopus**: 100 data points/API = 98% accuracy. We have ~75/tool, close enough with GBNF backup.
2. **LIMA**: 1,000 curated beat GPT-4 for general tasks. Our task is far more constrained.
3. **Gorilla**: ~1,600 examples beat GPT-4 on API calling. We're in the same range.
4. **FunctionGemma**: 600 examples took a 270M model from 10% to 90%+ accuracy.
5. **Qwen already knows JSON+tool calling**: We're refining, not teaching from scratch.
6. **GBNF guarantees format**: Even imperfect content will have valid structure.
7. **Structural verifier at runtime**: Third safety net catches semantic errors.

**One concern**: Lower LoRA rank (r=16 instead of 32) means slightly less capacity to learn complex patterns. If initial results are underwhelming, we can:
- Generate 300-500 more examples targeting weak spots
- Try r=32 with aggressive dropout (0.15-0.2) and 1 epoch
- Add curriculum learning: train on simple examples first, then edge cases

---

## Sources
- LIMA: Zhou et al., "LIMA: Less Is More for Alignment" (arXiv:2305.11206, 2023)
- AlpaGasus: Chen et al., "AlpaGasus: Training A Better Alpaca with Fewer Data" (2023)
- Phi-1: Gunasekar et al., "Textbooks Are All You Need" (arXiv:2306.11644, 2023)
- DEITA: Liu et al., "Data-Efficient Instruction Tuning for Alignment" (2024)
- Gorilla: Patil et al., "Gorilla: LLM Connected with Massive APIs" (arXiv, 2023)
- ToolBench: Qin et al., "ToolLLM: Facilitating LLMs to Master 16000+ APIs" (arXiv, 2023)
- Stanford Alpaca: Taori et al. (2023)
- Octopus: Chen et al., "Octopus v2: On-device language model for super agent" (arXiv:2404.01744, 2024)
- xLAM: Zhang et al., "xLAM: A Family of Large Action Models" (Salesforce, 2024)
- APIGen: Liu et al., "APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets" (2024)
- FunctionGemma: Google, "Function Calling with Gemma" (2025)
- QLoRA paper: Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (arXiv:2305.14314, 2023)
- Train on completions only: Sebastian Raschka, "Tips for LLM Pretraining and Fine-Tuning" (2024)
- GBNF constrained decoding: llama.cpp documentation, Ollama structured output docs
- Deduplication impact: Lee et al., "Deduplicating Training Data Makes Language Models Better" (ACL, 2022)
- Unsloth documentation: unsloth.ai
- Qwen 2.5 function calling docs: qwen.readthedocs.io

# Deployment Optimization Research: Qwen 2.5 3B on Jetson Orin Nano

**Target:** Fine-tuned Qwen 2.5 3B (QLoRA) -> GGUF -> Ollama on Jetson Orin Nano 8GB
**Current Baseline:** 84.4% semantic pass, 100% JSON valid, 99.2% schema match, ~2s/query on M3 Pro

---

## 1. Quantization Effects on Tool-Calling / Structured Output Quality

### Key Findings

**GGUF Quant Sizes for Qwen 2.5 3B:**

| Quant     | File Size | Bits/Weight | Quality Rating          |
|-----------|-----------|-------------|-------------------------|
| Q4_K_M    | ~1.93 GB  | 4-bit mixed | Good (recommended default) |
| Q5_K_M    | ~2.22 GB  | 5-bit mixed | High (noticeably better instruction following) |
| Q8_0      | ~3.3 GB   | 8-bit       | Near-lossless           |

**Impact on Structured Output:**
- K-quant methods (Q4_K_M, Q5_K_M) use intelligent bit allocation: attention/output layers get higher precision, feed-forward layers get lower. This preserves instruction-following better than uniform quantization.
- On Qwen 2.5 14B, Q5_K_M scored **66.83** on MMLU PRO vs Q4_K_M at **64.15** (~4% delta). Similar proportional gap expected at 3B.
- Anecdotal but consistent reports: Q5_K_M is "noticeably better at following instructions and not repeating phrases" compared to Q4_K_M.
- Lower quants (Q2, Q3) are unreliable for tool calls. Q4_K_M is the minimum viable for structured output.

**Critical insight:** Since your model is already fine-tuned for structured output, the fine-tuning itself acts as a mitigant against quantization degradation. Fine-tuned models retain structured output capability better under quantization than base models.

### Recommendation

| Option | Feasibility | Expected Impact |
|--------|------------|-----------------|
| **Q4_K_M** | Fits easily in 8GB with room for KV cache | Likely maintains ~83-84% semantic pass |
| **Q5_K_M** (recommended) | 2.22 GB model + ~2-3 GB KV cache = ~5 GB, fits | Likely +1-3% semantic accuracy, minimal speed cost |
| **Q8_0** | 3.3 GB model, tight on memory with context | Near-lossless but may limit context length |

**Action: Export as Q5_K_M first. Benchmark against Q4_K_M. Q5_K_M is the sweet spot for your 8GB constraint.**

---

## 2. Speculative Decoding & Inference Speedup on Jetson

### Expected Baseline Performance (No Optimization)

Real benchmarks from similar hardware:
- **Llama 3.2 3B on Jetson Orin Nano:** 18-22 tok/s (Q4, ~2.4 GB VRAM)
- **Qwen3-4B on Jetson Orin Nano Super:** 22-23 tok/s (Q4_0)

Your Qwen 2.5 3B Q5_K_M should achieve **~15-20 tok/s** on the standard Orin Nano 8GB. With average response of ~100-150 tokens for a voice assistant JSON response, that's **~5-10 seconds per response** (including prompt processing). This needs optimization.

### Speculative Decoding

**How it works:** A small "draft" model generates candidate tokens quickly; the main model verifies them in parallel batches.

**Feasibility on Jetson Orin Nano: MARGINAL**

- Requires loading TWO models simultaneously: draft model (~0.5-1 GB) + main model (~2.2 GB) + KV caches for both
- With 8 GB shared memory, this is tight but possible if draft model is very small
- llama.cpp supports speculative decoding natively (`--draft` flag)
- Reported speedups: 25-60% on suitable workloads
- **Problem:** For short structured outputs (~100 tokens), the overhead of managing two models may negate speedup benefits. Speculative decoding shines on longer generations (code, prose).

**Verdict: Not recommended for your use case.** The memory overhead isn't worth the modest speedup on short JSON responses.

### Better Alternatives for Speed

| Technique | Description | Feasibility | Impact |
|-----------|-------------|-------------|--------|
| **Flash Attention** | llama.cpp has built-in flash attention for CUDA | Already enabled by default | 10-20% speedup |
| **Reduced context length** | Set `num_ctx=1024` or less (voice assistant needs minimal context) | Easy, Ollama config | Major memory savings, faster prompt processing |
| **KV Cache quantization** | `OLLAMA_KV_CACHE_TYPE=q8_0` or `q4_0` | Experimental in Ollama | 30-50% KV memory reduction |
| **Prompt caching** | Ollama caches KV state for repeated system prompts | Automatic in Ollama | Eliminates re-processing of system prompt |
| **NVMe swap** | Use NVMe SSD for swap to handle memory spikes | Hardware setup | Prevents OOM crashes |
| **Disable GUI** | Headless Jetson frees ~500MB-1GB RAM | System config | More room for model + cache |

**Action: Run headless, set num_ctx=1024, enable KV cache quantization. Target: <3 seconds per query.**

---

## 3. Constrained Decoding / Grammar-Guided Generation

### How It Works in Ollama

Ollama supports structured output natively via the `format` parameter. Internally:
1. You provide a JSON Schema
2. Ollama converts it to a GBNF grammar
3. llama.cpp masks out tokens that would violate the grammar during decoding
4. **Result: 100% syntactically valid JSON output, guaranteed**

```python
# Ollama API with structured output
response = ollama.chat(
    model="voice-assistant",
    messages=[...],
    format={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["set_timer", "play_music", ...]},
            "parameters": {"type": "object"},
            "response": {"type": "string"}
        },
        "required": ["action", "parameters", "response"]
    }
)
```

### The Critical Trade-off: "Let Me Speak Freely" (Tam et al., 2024)

A key 2024 paper found that **strict format constraints degrade LLM reasoning ability:**

- JSON-mode constrained decoding significantly hurts performance on reasoning tasks
- The mechanism: rigid grammars prevent the model from generating intermediate reasoning tokens
- Classification tasks (close to your use case) are LESS affected than reasoning tasks
- Looser constraints perform better than strict ones

**However, for your specific use case, this is mostly a non-issue because:**

1. Your task is primarily **classification + slot-filling** (intent, parameters, response text), not multi-step reasoning
2. Your model is **fine-tuned specifically for this output format** — the model's probability distribution already strongly favors the correct JSON structure
3. The 0.8% invalid JSON in your current results is likely from edge cases where the model's probability mass leaks to non-JSON tokens — constrained decoding will fix this cleanly
4. Research shows constrained decoding **helps smaller models more** than larger ones

### Recommendation

**Use Ollama's `format` parameter with your exact JSON schema.**

| Metric | Without Grammar | With Grammar (expected) |
|--------|----------------|------------------------|
| JSON Valid | 99.2% (current) | **100%** (guaranteed) |
| Schema Match | 99.2% | **100%** (guaranteed) |
| Semantic Pass | 84.4% | **83-85%** (minimal impact for classification tasks) |
| Speed | Baseline | -5 to -10% (grammar checking overhead) |

**Net: Eliminates all structural failures. May cost 0-1% semantic accuracy. Massive win for production reliability.**

**Mitigation for any semantic quality loss:**
- Use `temperature: 0.1-0.3` for more deterministic output
- Include the schema description in your system prompt so the model "expects" the constraint
- Test with and without to measure actual impact on your specific eval set

---

## 4. Test-Time Techniques to Improve Accuracy

### 4a. Self-Consistency (Multiple Samples + Majority Vote)

**How:** Generate N responses (e.g., N=3-5) with temperature > 0, select most common answer.

**Feasibility on Jetson: POOR for real-time, GOOD for offline**
- At ~15-20 tok/s, generating 3 samples = 3x latency = 15-30 seconds. Unacceptable for voice assistant.
- Could work for a batch processing / quality validation pipeline
- Confidence-Informed Self-Consistency (CISC) reduces required samples but still 2x minimum

**Variant: Best-of-N with validation**
- Generate 2 samples, return the one that passes schema validation + confidence heuristic
- ~2x latency, potentially +2-4% accuracy on edge cases
- More practical than full self-consistency

**Verdict: Not recommended for real-time. Consider for offline eval/data quality pipeline.**

### 4b. Chain-of-Thought in Structured Output

**How:** Allow the model to "think" before producing the final JSON.

**Two approaches:**

1. **Hidden CoT (recommended):** Fine-tune with a `reasoning` field in JSON:
   ```json
   {
     "reasoning": "User wants to set a 5 minute timer for pasta",
     "action": "set_timer",
     "parameters": {"duration": 300, "label": "pasta"},
     "response": "Setting a 5 minute timer for pasta"
   }
   ```
   Then strip `reasoning` before returning to user. The model "thinks" within the JSON structure.

2. **Pre-JSON CoT:** Let model generate free text, then JSON. Incompatible with grammar-constrained decoding.

**Feasibility: HIGH**
- Approach 1 is compatible with constrained decoding
- Requires re-fine-tuning with reasoning field in training data
- Adds ~20-30 tokens per response (1-2 seconds extra)
- Expected impact: **+2-5% semantic accuracy**, especially on ambiguous queries

**Verdict: High-value technique. Requires training data augmentation. Implement in v2.**

### 4c. Temperature Tuning by Category

**How:** Use different temperatures for different query types.

| Category | Recommended Temp | Rationale |
|----------|-----------------|-----------|
| Timer/Alarm (deterministic) | 0.0-0.1 | Exact parameter extraction |
| Music/Media (creative) | 0.3-0.5 | Allow natural response variation |
| Ambiguous queries | 0.2-0.3 | Balance accuracy vs flexibility |
| Fallback/unknown | 0.1 | Conservative when uncertain |

**Feasibility: HIGH**
- Zero cost, implement in application logic
- Requires a simple router (could be based on keyword or a fast classifier)
- Or just use temp=0.1 globally for a voice assistant (you want consistency)

**Verdict: Use temperature 0.1 globally. Simple and effective for structured output.**

### 4d. Prompt-Level Ensembling

**How:** Use slightly different system prompts and aggregate results.

**Feasibility: POOR for real-time** (same latency issue as self-consistency)

**Better alternative: Prompt optimization**
- A/B test 3-5 system prompt variants on your eval set
- Pick the single best one
- This is a one-time offline effort with ongoing benefit

**Verdict: Do prompt optimization offline, not runtime ensembling.**

### Summary: Test-Time Techniques Priority

| Technique | Latency Cost | Accuracy Gain | Priority |
|-----------|-------------|---------------|----------|
| Temperature 0.1 | None | +1-2% | **Do now** |
| Grammar-constrained output | -5% speed | Eliminates structural errors | **Do now** |
| Prompt optimization (offline) | None at runtime | +1-3% | **Do now** |
| CoT in JSON (hidden reasoning) | +1-2 sec | +2-5% | **v2 (requires re-training)** |
| Best-of-2 with validation | 2x latency | +2-4% on edge cases | **Only if latency budget allows** |
| Self-consistency N=5 | 5x latency | +3-5% | **Offline eval only** |

---

## 5. Ollama-Specific Optimizations for Jetson Orin Nano

### System Configuration

```bash
# 1. Run headless (free ~500MB-1GB RAM)
sudo systemctl set-default multi-user.target
sudo reboot

# 2. Maximize GPU memory allocation
# In /etc/nv_boot_control.conf or via nvpmodel
sudo nvpmodel -m 0  # Max performance mode (if available)
sudo jetson_clocks   # Max clocks

# 3. NVMe SSD for model storage + swap
# Models load faster from NVMe vs SD card
sudo fallocate -l 8G /mnt/nvme/swapfile
sudo chmod 600 /mnt/nvme/swapfile
sudo mkswap /mnt/nvme/swapfile
sudo swapon /mnt/nvme/swapfile

# 4. Monitor resources
tegrastats  # Real-time CPU/GPU/memory monitoring
```

### Ollama Environment Variables

```bash
# Context length (voice assistant needs minimal context)
export OLLAMA_CONTEXT_LENGTH=1024   # or 2048 max

# KV Cache quantization (experimental, saves memory)
export OLLAMA_KV_CACHE_TYPE=q8_0    # or q4_0 for more aggressive

# Keep model loaded (avoid reload latency)
export OLLAMA_KEEP_ALIVE=-1         # Never unload

# Single model, single request (voice assistant)
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1

# GPU layers (force full GPU offload)
export OLLAMA_GPU_LAYERS=999        # All layers on GPU

# Ollama model storage on NVMe
export OLLAMA_MODELS=/mnt/nvme/ollama/models
```

### Memory Budget (Estimated)

| Component | Memory |
|-----------|--------|
| System / JetPack overhead | ~1.0 GB |
| Qwen 2.5 3B Q5_K_M model weights | ~2.2 GB |
| KV Cache (1024 ctx, Q8) | ~0.5-1.0 GB |
| Ollama runtime overhead | ~0.3 GB |
| **Total** | **~4.0-4.5 GB** |
| **Remaining for OS/app** | **~3.5-4.0 GB** |

This leaves comfortable headroom. You could even try Q8_0 quantization (~3.3 GB) if accuracy is paramount.

### Key Ollama Features to Leverage

1. **Prompt Caching:** Ollama automatically caches the KV state of the system prompt. For a voice assistant with a fixed system prompt, this means the first-token latency after the first query is significantly reduced.

2. **Modelfile Optimization:** Create a custom Modelfile with baked-in parameters:
   ```
   FROM ./qwen25-3b-voice-assistant-q5km.gguf
   PARAMETER temperature 0.1
   PARAMETER num_ctx 1024
   PARAMETER stop "<|im_end|>"
   PARAMETER num_predict 256
   SYSTEM """You are a voice assistant..."""
   ```

3. **CUDA Auto-detection:** Ollama on Jetson with JetPack automatically uses CUDA. Verify with:
   ```bash
   ollama ps  # Should show GPU layers
   ```

---

## 6. Model Distillation: Better Training Data from Larger Models

### State of the Art (2024-2025)

The most impactful approach for your use case is **synthetic data augmentation from a larger teacher model**, not traditional logit-based distillation (which requires access to teacher model internals).

### Recommended Pipeline

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Larger Teacher  │────>│ Generate Diverse  │────>│ Fine-tune Qwen  │
│  (Qwen 2.5 7B   │     │ Training Examples │     │ 2.5 3B on       │
│   or 14B or API) │     │ with Rationales   │     │ Combined Data   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Technique 1: "Distilling Step-by-Step" (Hsieh et al., 2023)

- Extract rationales (reasoning traces) from a larger model alongside the final answers
- Train the smaller model on both rationales and answers
- **Result:** Smaller models outperform larger ones with less training data
- Paper showed models trained with rationale distillation needed <3% of original training data

**Applied to your case:**
1. Take your 128 eval examples + expand to 1000+ diverse scenarios
2. Run them through Qwen 2.5 14B (or 72B via API) with CoT prompting
3. Collect: input -> reasoning -> structured JSON output
4. Fine-tune Qwen 2.5 3B on this enriched dataset
5. Expected: **+3-8% semantic accuracy**

### Technique 2: Targeted Failure Mining

1. Identify the ~16% of queries where your 3B model fails semantic evaluation
2. Generate variations of these failure cases using a larger model
3. Get correct responses from the larger model
4. Fine-tune specifically on hard cases
5. This is essentially **hard example mining** — the most data-efficient approach

### Technique 3: Multi-Turn Data Augmentation

For a voice assistant, generate multi-turn conversation training data:
1. Use a larger model to generate realistic user follow-ups
2. Include edge cases: corrections, clarifications, multi-intent queries
3. This builds robustness that single-turn training misses

### Feasibility Assessment

| Approach | Teacher Model | Compute Cost | Expected Gain | Effort |
|----------|--------------|-------------|---------------|--------|
| **Synthetic data from 7B** | Run locally | Low (hours) | +2-4% | Medium |
| **Synthetic data from 14B** | Run locally (needs 16GB+ GPU) | Medium | +3-5% | Medium |
| **Synthetic data from 72B/API** | Cloud API cost | Higher quality | +5-8% | Low effort, $ cost |
| **Hard example mining** | Any teacher | Low | +3-5% on tail | **Highest ROI** |
| **Rationale distillation** | Any teacher | Medium | +3-8% | High (retrain with reasoning) |

**Action: Start with hard example mining (Technique 2). Highest ROI, lowest effort.**

---

## Priority Roadmap

### Phase 1: Immediate (No Retraining)
1. Export model as **Q5_K_M GGUF**
2. Configure Ollama with optimized settings (num_ctx=1024, temp=0.1, keep_alive=-1)
3. Enable **grammar-constrained output** via `format` parameter
4. Set up Jetson headless with NVMe, max clocks
5. Benchmark: target **<3 seconds/query, 100% valid JSON**

### Phase 2: Quick Wins (1-2 weeks)
6. Run **hard example mining**: identify failure patterns, generate targeted training data from 14B/72B
7. **Prompt optimization**: A/B test 5 system prompt variants on eval set
8. Re-fine-tune on augmented dataset
9. Target: **88-90% semantic pass rate**

### Phase 3: Quality Push (2-4 weeks)
10. Implement **hidden CoT** (reasoning field in JSON) — requires training data augmentation
11. Full **rationale distillation** pipeline from 14B teacher
12. Category-specific temperature routing (if variance analysis shows benefit)
13. Target: **90-93% semantic pass rate**

### Phase 4: Production Hardening
14. Comprehensive Jetson thermal/power testing
15. Fallback logic: if response confidence is low, escalate to cloud model
16. Monitoring: log all queries + responses for continuous improvement
17. A/B test Q5_K_M vs Q8_0 on actual Jetson hardware

---

## Expected End State

| Metric | Current | After Phase 1 | After Phase 3 |
|--------|---------|---------------|---------------|
| Semantic Pass | 84.4% | 84-85% | 90-93% |
| JSON Valid | 99.2% | **100%** | **100%** |
| Schema Match | 99.2% | **100%** | **100%** |
| Latency (Jetson) | Unknown | ~3-5 sec | ~3-5 sec |
| Memory Usage | N/A | ~4.5 GB / 8 GB | ~4.5 GB / 8 GB |

# LLM on NVIDIA Jetson Orin Nano 8GB — Voice Assistant Research

## Executive Summary

The Jetson Orin Nano 8GB is a viable platform for a fully local voice assistant
(STT + LLM + TTS) with careful model selection and memory management. The
recommended configuration is:

- **LLM:** Qwen 2.5 1.5B (Q4_K_M) or Llama 3.2 1B (Q4_K_M)
- **Engine:** llama.cpp with CUDA (primary) or Ollama (convenience)
- **STT:** whisper.cpp (tiny/base model)
- **TTS:** Piper (ONNX)
- **Expected latency:** ~1.5–2.2s end-to-end for voice response

---

## 1. LLM Models That Fit in 8GB

### Memory Reality Check

The Jetson Orin Nano has **8GB unified LPDDR5** shared between CPU and GPU. After
accounting for:
- OS + JetPack overhead: **~1.8–2.2 GB**
- CUDA context: **~200–400 MB**
- STT model (Whisper tiny/base): **~0.8–1.2 GB**
- TTS model (Piper): **~0.3–0.5 GB**

**Remaining for LLM: ~3.5–5.0 GB** (including KV cache)

### Model Comparison Table

| Model | Params | Q4_K_M Size | Q8_0 Size | Fits w/ STT+TTS? | Quality Rating |
|---|---|---|---|---|---|
| **Qwen 2.5 0.5B** | 0.5B | ~0.4 GB | ~0.6 GB | Yes (comfortable) | Basic, limited |
| **TinyLlama 1.1B** | 1.1B | ~0.7 GB | ~1.2 GB | Yes (comfortable) | Decent chat |
| **SmolLM 1.7B** | 1.7B | ~1.0 GB | ~1.8 GB | Yes (comfortable) | Good for size |
| **Qwen 2.5 1.5B** | 1.5B | ~1.0 GB | ~1.6 GB | Yes (comfortable) | **Best quality/size** |
| **Llama 3.2 1B** | 1.2B | ~0.8 GB | ~1.3 GB | Yes (comfortable) | Strong instruction following |
| **Gemma 2 2B** | 2.6B | ~1.5 GB | ~2.8 GB | Yes (tight) | Good reasoning |
| **Llama 3.2 3B** | 3.2B | ~2.0 GB | ~3.5 GB | Yes (tight, Q4 only) | **Best quality that fits** |
| **Phi-3.5 Mini** | 3.8B | ~2.3 GB | ~4.0 GB | Marginal (Q4 only) | Excellent reasoning |
| **Qwen 2.5 3B** | 3.1B | ~1.9 GB | ~3.3 GB | Yes (tight, Q4 only) | Strong multilingual |
| **Phi-2** | 2.7B | ~1.6 GB | ~2.9 GB | Yes (tight) | Good but older |

### Quantization Recommendations

| Quantization | Memory Savings | Quality Impact | Recommendation |
|---|---|---|---|
| **Q4_K_M** | ~75% vs FP16 | Minimal for <3B models | **Primary choice** |
| **Q4_K_S** | ~76% vs FP16 | Slightly more loss | Good fallback |
| **IQ4_XS** | ~78% vs FP16 | Small additional loss | When memory is critical |
| **Q5_K_M** | ~69% vs FP16 | Very minimal | If memory allows |
| **Q8_0** | ~50% vs FP16 | Near-lossless | Only for ≤1.5B models |
| **Q3_K_M** | ~82% vs FP16 | Noticeable degradation | Last resort |

**Key insight:** For models ≤1.5B, you can afford Q8_0 and still fit the full
pipeline. For 3B+ models, Q4_K_M is mandatory.

### Top Recommendations (Ranked)

1. **Qwen 2.5 1.5B Q4_K_M** — Best quality-to-memory ratio. Excellent
   instruction following, multilingual support. ~1.0 GB model weight + ~0.3 GB
   KV cache at 2048 context.

2. **Llama 3.2 3B Q4_K_M** — Best absolute quality that fits. ~2.0 GB model
   weight. Use this if you run Whisper tiny (not base) and keep context ≤2048.

3. **Llama 3.2 1B Q4_K_M** — Safe choice with plenty of memory headroom. Good
   for longer conversations (4096 context possible).

4. **Qwen 2.5 3B Q4_K_M** — Similar to Llama 3.2 3B, with stronger multilingual
   capabilities if needed.

---

## 2. Inference Engines for Jetson

### Engine Comparison

| Engine | Jetson Support | CUDA Accel | Setup Ease | Performance | API Server | Recommendation |
|---|---|---|---|---|---|---|
| **llama.cpp** | Excellent | Yes (SM87) | Medium | Very Good | Built-in | **Primary choice** |
| **Ollama** | Good | Yes (via llama.cpp) | Easy | Good (~10-15% overhead) | Built-in OpenAI API | **Best for prototyping** |
| **TensorRT-LLM** | Limited* | Yes (native) | Hard | Best | Via trtllm-serve | Production optimization |
| **MLC-LLM** | Experimental | Yes | Medium | Good | Built-in REST | Alternative |
| **ExLlamaV2** | Partial | CUDA only | Medium | Good (GPTQ focus) | Via tabbyAPI | Niche use |
| **vLLM** | Not recommended | Yes | Hard | N/A | Built-in | **Too heavy for 8GB** |

### Detailed Engine Notes

#### llama.cpp (Recommended Primary)
- **Build for Jetson:**
  ```bash
  cmake -B build -DLLAMA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
  cmake --build build --config Release -j$(nproc)
  ```
- **Compute capability 87** for Orin's Ampere GPU
- Full GPU offload with `-ngl 99`
- Flash Attention support (`-fa 1`) boosts prefill speed
- Built-in HTTP server with OpenAI-compatible API:
  ```bash
  ./llama-server -m model.gguf -ngl 99 -c 2048 -fa \
    --host 0.0.0.0 --port 8080
  ```
- Supports GGUF format (widest model availability)
- ARM NEON fallback for any layers that don't fit on GPU

#### Ollama
- Wraps llama.cpp internally
- One-command install and model management
- Native OpenAI-compatible API at `http://localhost:11434/v1/`
- ~10-15% overhead vs raw llama.cpp
- Pre-built Jetson ARM64 binaries available
- Best for rapid prototyping; switch to raw llama.cpp for production

#### TensorRT-LLM
- **v0.12.0-jetson branch** available but complex
- Engine building often OOM's on the Nano itself — cross-compile on PC
- 30-50% faster than llama.cpp when properly optimized
- AWQ quantization preferred (not GGUF)
- **Not recommended for initial development** — use for optimization later
- JetPack 6.2+ "Super Mode" unlocks 67 TOPS (up from 40)

#### MLC-LLM (Apache TVM based)
- Compiles models to optimized CUDA kernels
- Good ARM64/CUDA support
- REST API available
- Compilation step can be time-consuming
- Viable alternative if llama.cpp doesn't meet needs

#### ExLlamaV2
- Primarily designed for desktop NVIDIA GPUs
- Partial Jetson support (CUDA works, but some kernels may not)
- GPTQ quantization focus (less model variety than GGUF)
- Not recommended as primary engine for Jetson

#### vLLM
- **Not recommended** — designed for server-class GPUs
- Memory overhead (PagedAttention, scheduler) exceeds Jetson budget
- Minimum practical requirement ~16GB VRAM

---

## 3. Memory Budget Analysis

### Full Voice Assistant Pipeline Budget

```
Total Unified Memory:                    8192 MB
─────────────────────────────────────────────────
OS + Desktop (headless recommended):    -1800 MB  (1500 MB if truly headless)
CUDA Driver + Context:                   -300 MB
Whisper.cpp (tiny model, CUDA):          -400 MB  (base: ~750 MB)
Whisper.cpp (small model, CUDA):         -950 MB  (NOT recommended)
Piper TTS (ONNX, medium voice):         -300 MB
─────────────────────────────────────────────────
Available for LLM + KV Cache:          ~5400 MB  (with Whisper tiny)
                                        ~5050 MB  (with Whisper base)
                                        ~4550 MB  (with Whisper small)

KV Cache Budget (2048 ctx, Q4):          -300 MB  (for 1.5B model)
                                         -500 MB  (for 3B model)
Safety Margin (ZRAM, buffers):           -500 MB
─────────────────────────────────────────────────
PRACTICAL LLM WEIGHT BUDGET:           ~4100 MB  (with Whisper tiny)
                                        ~3750 MB  (with Whisper base)
```

### Configuration Scenarios

#### Scenario A: Maximum LLM Quality (Tight Memory)
| Component | Model | Memory |
|---|---|---|
| OS (headless) | JetPack 6.2 | 1500 MB |
| STT | whisper.cpp tiny | 400 MB |
| TTS | Piper medium | 300 MB |
| LLM | Llama 3.2 3B Q4_K_M | 2000 MB |
| KV Cache | 2048 tokens | 500 MB |
| CUDA + buffers | - | 500 MB |
| **Total** | | **5200 MB** |
| **Free** | | **~3000 MB** (safety) |

#### Scenario B: Balanced (Recommended)
| Component | Model | Memory |
|---|---|---|
| OS (headless) | JetPack 6.2 | 1500 MB |
| STT | whisper.cpp base | 750 MB |
| TTS | Piper medium | 300 MB |
| LLM | Qwen 2.5 1.5B Q4_K_M | 1000 MB |
| KV Cache | 2048 tokens | 300 MB |
| CUDA + buffers | - | 500 MB |
| **Total** | | **4350 MB** |
| **Free** | | **~3850 MB** (comfortable) |

#### Scenario C: Maximum Headroom
| Component | Model | Memory |
|---|---|---|
| OS (headless) | JetPack 6.2 | 1500 MB |
| STT | whisper.cpp tiny | 400 MB |
| TTS | Piper small | 200 MB |
| LLM | Qwen 2.5 1.5B Q8_0 | 1600 MB |
| KV Cache | 4096 tokens | 500 MB |
| CUDA + buffers | - | 500 MB |
| **Total** | | **4700 MB** |
| **Free** | | **~3500 MB** |

### Model Swapping & Unified Memory

**Can models be swapped in/out?**
- Yes, but it's slow (1-3 seconds for a 2GB model from NVMe)
- llama.cpp/Ollama support model unloading and reloading
- Better strategy: **keep all models resident** since unified memory
  allows the CPU and GPU to share the same physical memory pages

**Unified Memory Advantages on Jetson:**
- No PCIe transfer bottleneck (unlike desktop GPUs)
- Zero-copy between CPU and GPU workloads
- Model weights loaded once, accessible by both CPU and GPU
- LPDDR5 at 68 GB/s (102 GB/s in Super Mode) — this bandwidth directly
  determines token generation speed since LLM inference is memory-bound
- Enables running some layers on CPU and others on GPU seamlessly

**ZRAM & Swap Recommendations:**
- Enable ZRAM (default in JetPack 6.x) for ~10-12 GB effective memory
- Add 8 GB NVMe swap file as safety net
- Never rely on swap for active model weights (too slow for real-time)

---

## 4. Performance Expectations

### Token Generation Speed (Batch Size 1)

All benchmarks assume: JetPack 6.2, 25W MAXN mode, `jetson_clocks` enabled,
full GPU offload (`-ngl 99`), Flash Attention on.

| Model | Quant | Generation (tok/s) | Prefill (tok/s) | TTFT* (ms) |
|---|---|---|---|---|
| Qwen 2.5 0.5B | Q4_K_M | ~50-60 | ~1000+ | ~50-80 |
| TinyLlama 1.1B | Q4_K_M | 35-45 | ~800 | ~80-120 |
| Qwen 2.5 1.5B | Q4_K_M | 30-35 | ~750 | ~100-150 |
| Llama 3.2 1B | Q4_K_M | 35-42 | ~800 | ~80-120 |
| SmolLM 1.7B | Q4_K_M | 28-33 | ~700 | ~120-160 |
| Gemma 2 2B | Q4_K_M | 25-30 | ~650 | ~150-200 |
| Qwen 2.5 3B | Q4_K_M | 22-28 | ~600 | ~180-250 |
| Llama 3.2 3B | Q4_K_M | 22-28 | ~600 | ~180-250 |
| Phi-3.5 Mini 3.8B | Q4_K_M | 20-26 | ~550 | ~200-300 |

*TTFT = Time to First Token (depends on prompt length; values assume ~100 token prompt)*

### With Super Mode (JetPack 6.2+)

Super Mode increases memory bandwidth from 68 GB/s to 102 GB/s and compute
from 40 TOPS to 67 TOPS. Expected improvement: **~30-50% faster generation**.

| Model | Quant | Normal (tok/s) | Super Mode (tok/s) |
|---|---|---|---|
| Qwen 2.5 1.5B | Q4_K_M | 30-35 | ~40-50 |
| Llama 3.2 3B | Q4_K_M | 22-28 | ~30-38 |

### End-to-End Voice Assistant Latency

```
User speaks → [silence detection: ~300ms]
           → [STT processing: ~300-500ms for Whisper tiny]
           → [LLM time to first token: ~100-250ms]
           → [LLM generates ~20 tokens for first sentence: ~500-800ms]
           → [TTS synthesizes first sentence: ~200-400ms]
           → User hears response

Total: ~1.4 - 2.2 seconds (first audio output)
```

### Is It Fast Enough for Conversation?

**Yes, with caveats:**

- **30+ tok/s** is comfortable for streaming voice output. TTS can begin
  synthesizing as soon as the first sentence is complete (~15-20 tokens).
- **20-25 tok/s** is usable but has perceptible pauses between sentences.
- **<15 tok/s** feels sluggish for voice interaction.

**Human speech is ~150 words/minute (~2.5 words/sec, ~3.3 tokens/sec).**
Even 20 tok/s generates text ~6x faster than speech, so the bottleneck
is TTS synthesis speed, not LLM generation.

**Recommendation:** A 1-1.5B model at 30-45 tok/s provides the best
conversational experience. A 3B model at 22-28 tok/s is acceptable but
you'll notice slightly longer pauses before the first sentence begins.

---

## 5. API Design for LLM on Server

### Recommended Architecture

```
┌─────────────────────────────────────────────────┐
│               Jetson Orin Nano                  │
│                                                 │
│  ┌──────────┐  ┌──────────────┐  ┌───────────┐ │
│  │ whisper   │  │ llama-server │  │  Piper    │ │
│  │ .cpp      │  │ (OpenAI API) │  │  TTS      │ │
│  │ server    │  │ :8080        │  │  server   │ │
│  │ :8081     │  │              │  │  :8082    │ │
│  └──────────┘  └──────────────┘  └───────────┘ │
│         │              │               │        │
│         └──────────────┼───────────────┘        │
│                        │                        │
│              ┌─────────┴────────┐               │
│              │  Orchestrator    │               │
│              │  (Python/Go)     │               │
│              │  :3000           │               │
│              └──────────────────┘               │
└─────────────────────────────────────────────────┘
```

### llama.cpp Server (OpenAI-Compatible)

The built-in `llama-server` provides a fully OpenAI-compatible API:

```bash
# Launch llama.cpp server
./llama-server \
  --model qwen2.5-1.5b-q4_k_m.gguf \
  --n-gpu-layers 99 \
  --ctx-size 2048 \
  --flash-attn \
  --host 0.0.0.0 \
  --port 8080 \
  --threads 4 \
  --n-predict 256 \
  --chat-template chatml
```

**Endpoints provided:**
- `POST /v1/chat/completions` — OpenAI-compatible chat (streaming & non-streaming)
- `POST /v1/completions` — Raw completions
- `POST /v1/embeddings` — Embeddings
- `GET /health` — Health check
- `GET /metrics` — Prometheus metrics

### Streaming Token Generation

```python
import httpx
import json

async def stream_llm_response(messages: list[dict], max_tokens: int = 256):
    """Stream tokens from llama.cpp server."""
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            "http://localhost:8080/v1/chat/completions",
            json={
                "model": "qwen2.5-1.5b",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "stream": True,
            },
            timeout=30.0,
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"]
                    if "content" in delta:
                        yield delta["content"]
```

### System Prompt & Context Management

```python
# Voice assistant system prompt — keep SHORT to save tokens
SYSTEM_PROMPT = """You are a helpful voice assistant. Keep responses concise
and conversational. Respond in 1-3 short sentences unless asked for detail.
Do not use markdown, lists, or formatting — your output will be spoken aloud."""

# Context management for 2048 token budget
class ConversationManager:
    def __init__(self, max_context_tokens=2048, max_history_turns=6):
        self.max_context_tokens = max_context_tokens
        self.max_history_turns = max_history_turns
        self.system_prompt = SYSTEM_PROMPT
        self.history: list[dict] = []

    def add_turn(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        # Sliding window: keep only recent turns
        if len(self.history) > self.max_history_turns * 2:
            self.history = self.history[-self.max_history_turns * 2:]

    def get_messages(self) -> list[dict]:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history)
        return messages

    def estimate_tokens(self) -> int:
        """Rough estimate: 1 token ≈ 4 chars for English."""
        total_chars = sum(len(m["content"]) for m in self.get_messages())
        return total_chars // 4

    def trim_to_budget(self, reserve_for_response=256):
        """Remove oldest turns until context fits."""
        budget = self.max_context_tokens - reserve_for_response
        while self.estimate_tokens() > budget and len(self.history) > 2:
            self.history.pop(0)  # Remove oldest turn
```

### Conversation History Strategy

For a voice assistant on constrained hardware:

1. **Sliding window** of 4-6 conversation turns (not tokens)
2. **System prompt ≤100 tokens** — every token counts
3. **Max response length: 128-256 tokens** — voice responses should be short
4. **Context limit: 2048 tokens** — keeps KV cache memory manageable
5. **No RAG** unless absolutely necessary — each retrieval chunk eats context
6. **Summarize old context** — if multi-turn is needed, periodically summarize
   prior conversation into a shorter "memory" message

### Alternative: Ollama as Backend

If using Ollama instead of raw llama.cpp:

```bash
# Ollama provides OpenAI-compatible API at /v1/
ollama serve  # Listens on :11434

# API endpoint: http://localhost:11434/v1/chat/completions
# Same OpenAI format — drop-in replacement for llama-server
```

---

## 6. Optimization Strategies

### Quantization Formats

| Format | Tool | GPU Accel | Size vs FP16 | Notes |
|---|---|---|---|---|
| **GGUF Q4_K_M** | llama.cpp | CUDA | ~25% | **Best for Jetson** — widest compatibility |
| **GGUF Q8_0** | llama.cpp | CUDA | ~50% | Use for ≤1.5B models when memory allows |
| **AWQ INT4** | TensorRT-LLM | TensorRT | ~25% | Best perf with TRT, harder setup |
| **GPTQ INT4** | ExLlamaV2 | CUDA | ~25% | Desktop-focused, partial Jetson support |
| **GGUF IQ4_XS** | llama.cpp | CUDA | ~22% | Extra compression, minimal quality loss |

**Recommendation:** Start with GGUF Q4_K_M. It's the safest, most widely
supported, and performs well on Jetson's Ampere GPU.

### KV Cache Optimization

The KV cache grows linearly with context length and is a major memory consumer:

```
KV Cache Memory ≈ 2 × n_layers × n_heads × head_dim × context_len × precision

Example: Qwen 2.5 1.5B at 2048 context, FP16 KV:
  2 × 28 × 12 × 128 × 2048 × 2 bytes ≈ 350 MB

Example: Llama 3.2 3B at 2048 context, FP16 KV:
  2 × 28 × 24 × 128 × 2048 × 2 bytes ≈ 700 MB
```

**Optimization techniques:**

1. **Limit context to 2048 tokens** — saves 50% KV memory vs 4096 context.
   For voice assistant, 2048 is more than sufficient.

2. **Quantized KV cache (Q8 or Q4)** — llama.cpp supports `--cache-type-k q8_0`
   and `--cache-type-v q8_0` to halve KV memory:
   ```bash
   ./llama-server -m model.gguf -ngl 99 -c 2048 \
     --cache-type-k q8_0 --cache-type-v q8_0
   ```

3. **Grouped Query Attention (GQA)** — Llama 3.2 and Qwen 2.5 use GQA, which
   already reduces KV cache by 4-8x compared to full multi-head attention.

4. **Prompt caching** — llama.cpp supports caching the system prompt's KV
   state, so it doesn't need to be recomputed for each request.

### Context Length Recommendations

| Use Case | Context Length | KV Memory (1.5B model) | KV Memory (3B model) |
|---|---|---|---|
| **Voice assistant (short turns)** | 1024 | ~175 MB | ~350 MB |
| **Voice assistant (with history)** | 2048 | ~350 MB | ~700 MB |
| **Extended conversation** | 4096 | ~700 MB | ~1400 MB (too much!) |

**Rule of thumb:** Never exceed 2048 context on the Orin Nano when running
the full STT+LLM+TTS pipeline. Use 4096 only if the LLM is the sole workload.

### Speculative Decoding

Speculative decoding uses a small "draft" model to predict tokens, then a larger
"target" model verifies them in a single forward pass. On Jetson Orin Nano:

- **Not practical for the voice assistant use case.** You'd need both models in
  memory simultaneously, and the target models that benefit from speculation
  (7B+) don't fit alongside STT+TTS.
- **Self-speculative decoding** (using quantized self as drafter) is an emerging
  technique but not yet well-supported in llama.cpp for Jetson.
- **Better ROI:** Instead of speculation, just use a smaller model at higher
  quantization. The 1.5B model at 35 tok/s is already fast enough.

### Additional Optimizations

1. **Enable Super Mode (JetPack 6.2+):**
   ```bash
   sudo nvpmodel -m 2  # Or appropriate MAXN_SUPER mode
   sudo jetson_clocks   # Lock clocks at maximum
   ```

2. **Flash Attention:** Always enable (`-fa` flag in llama.cpp). Reduces memory
   usage and speeds up prefill significantly on Ampere.

3. **Batch decode:** Not applicable for voice assistant (batch size 1 always).

4. **Continuous batching:** Not needed for single-user voice assistant.

5. **Model warm-up:** Send a dummy request at startup to ensure CUDA kernels
   are compiled and weights are loaded into GPU memory.

6. **Active cooling:** Sustained inference at 25W will cause thermal throttling
   in passive enclosures. Use a fan or heatsink with active airflow.

7. **Run headless:** Disabling the desktop compositor frees ~300 MB of GPU
   memory and eliminates display-related GPU contention.

---

## 7. Final Recommendation: Production Configuration

### Recommended Stack

```
Hardware:  Jetson Orin Nano 8GB (Super Mode enabled)
OS:        JetPack 6.2, headless Ubuntu 22.04
Storage:   NVMe SSD (for models + 8GB swap)

STT:       whisper.cpp (tiny.en model, CUDA)     ~400 MB
LLM:       Qwen 2.5 1.5B Q4_K_M (GGUF)          ~1000 MB
TTS:       Piper (en_US-amy-medium, ONNX)         ~300 MB
Engine:    llama.cpp server (CUDA, SM87)

Context:   2048 tokens
KV Cache:  Q8 quantized
History:   6-turn sliding window
Max Response: 256 tokens
```

### Expected Performance

| Metric | Value |
|---|---|
| LLM generation speed | 30-50 tok/s (Super Mode) |
| Time to first token | ~100-200 ms |
| End-to-end voice latency | ~1.5-2.0 seconds |
| Total memory usage | ~4.5-5.0 GB of 8 GB |
| Power consumption | ~15-25W |

### Upgrade Path

If quality needs to improve:
1. **Swap to Llama 3.2 3B Q4_K_M** — better reasoning, ~22-35 tok/s
2. **Add TensorRT-LLM** — 30-50% speed boost but complex setup
3. **Cross-compile TRT engines on a PC** — avoids OOM during engine build
4. **Consider Jetson Orin NX 16GB** — doubles available memory for 7B models

### Quick Start Commands

```bash
# 1. Enable maximum performance
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. Build llama.cpp with CUDA
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build -DLLAMA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build --config Release -j$(nproc)

# 3. Download model
wget https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

# 4. Launch server
./build/bin/llama-server \
  --model qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --n-gpu-layers 99 \
  --ctx-size 2048 \
  --flash-attn \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --host 0.0.0.0 \
  --port 8080 \
  --threads 4 \
  --n-predict 256

# 5. Test
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a helpful voice assistant. Be concise."},
      {"role": "user", "content": "What is the weather like?"}
    ],
    "max_tokens": 128,
    "stream": true
  }'
```

---

## Sources & References

- NVIDIA Jetson AI Lab containers (dusty-nv/jetson-containers)
- llama.cpp GitHub repository (ggerganov/llama.cpp)
- NVIDIA Developer Forums — Jetson Orin Nano benchmarks
- TensorRT-LLM v0.12.0-jetson branch documentation
- JetPack 6.2 release notes (Super Mode)
- Hugging Face model cards (Qwen, Llama, Phi, Gemma)
- Community benchmarks from r/LocalLLaMA and r/JetsonNano

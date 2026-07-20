# TTS & STT on NVIDIA Jetson Orin Nano 8GB: Research Findings

## Executive Summary

The Jetson Orin Nano 8GB can run a complete voice assistant pipeline (wake word + STT + LLM + TTS) with careful memory management. The recommended stack for best quality/performance/memory tradeoff:

| Component | Recommended | Memory | Latency |
|-----------|-------------|--------|---------|
| **Wake Word** | OpenWakeWord | ~50-150 MB | Always-on, negligible |
| **STT** | WhisperTRT (base.en) | ~439 MB | ~0.86s for 20s audio |
| **LLM** | Llama 3.2 3B (INT4) | ~3.5-4.0 GB | Depends on context |
| **TTS** | Kokoro-82M or Piper | ~200-300 MB | <200ms TTFA |
| **OS (headless)** | JetPack 6.1+ | ~1.0 GB | - |
| **Total** | | **~5.7-6.8 GB** | **~1.2 GB margin** |

---

## 1. STT/ASR Options

### 1.1 Whisper (Standard PyTorch)

Whisper model sizes and their fit on the 8GB Orin Nano:

| Model | Parameters | VRAM (PyTorch) | Speed (20s audio) | Accuracy | Viable? |
|-------|-----------|----------------|-------------------|----------|---------|
| **tiny.en** | 39M | ~390 MB | ~1.5s | Acceptable | Yes |
| **base.en** | 74M | ~666 MB | ~2.55s | Good | Yes |
| **small.en** | 244M | ~1.5 GB | ~6-8s | Very Good | Yes (tight) |
| **medium.en** | 769M | ~3.0 GB | ~15-20s | Excellent | Marginal (no room for LLM) |
| **large-v3** | 1.55B | ~5.5 GB | Not real-time | Best | No (won't fit with other components) |

**Verdict:** Standard PyTorch Whisper is too slow for real-time use on Orin Nano. Always use an optimized backend.

### 1.2 Faster-Whisper (CTranslate2)

- Uses CTranslate2 optimized inference engine
- **~1.9x speedup** over standard PyTorch Whisper
- `base.en` processes 20s of audio in **~1.30s**
- Memory usage: **~550 MB** for base.en
- Supports INT8 quantization for further memory reduction
- ARM64 builds available but CTranslate2 ARM support can be finicky
- **Good middle-ground** if TensorRT is too complex to set up

### 1.3 WhisperTRT (TensorRT-Optimized) -- RECOMMENDED

- Uses NVIDIA TensorRT for maximum Jetson performance
- **~3x speedup** over standard PyTorch
- **~1.5-2x speedup** over Faster-Whisper
- `base.en` processes 20s of audio in **~0.86s**
- Memory usage: **~439 MB** for base.en (most efficient)
- Two paths:
  - **Easy:** `NVIDIA-AI-IOT/whisper_trt` -- auto-converts on first run
  - **Advanced:** TensorRT-LLM with separate encoder/decoder engines
- Available via `dustynv/whisper` Jetson container

### 1.4 NVIDIA Riva ASR

- Production-grade, gRPC-based streaming ASR
- Uses Conformer-CTC/Transducer models optimized with TensorRT
- **Near-instant streaming transcription** in MAXN_SUPER mode
- Consumes **5.5-7.0 GB** for ASR + TTS combined (dominates the 8GB budget)
- Requires JetPack 6.1+ and Riva 2.19.0+ (ARM64 container)
- **Limitation:** Leaves almost no room for a local LLM
- **Best for:** Dedicated STT/TTS appliance without local LLM, or paired with cloud LLM

### 1.5 Vosk

- Kaldi-based, lightweight, offline STT
- **RTF < 0.2** (processes 1s audio in ~0.2s) -- fastest option
- Runs on **CPU only** by default (GPU not needed)
- Small models: ~40-50 MB model size, ~150-250 MB runtime memory
- **Native streaming API** with partial results as user speaks
- Pre-compiled ARM64 wheels available (`pip install vosk`)
- **Tradeoff:** Lower accuracy than Whisper, especially for diverse accents/noisy environments
- **Best for:** Simple voice commands, keyword spotting, ultra-low-resource scenarios

### 1.6 STT Comparison Summary

| Engine | Speed (20s audio) | Memory | Accuracy | Streaming | Setup Complexity |
|--------|-------------------|--------|----------|-----------|-----------------|
| **WhisperTRT base.en** | ~0.86s | ~439 MB | Good | Chunked | Medium |
| **Faster-Whisper base.en** | ~1.30s | ~550 MB | Good | Chunked | Low |
| **Vosk (small)** | ~0.2s (RTF) | ~200 MB | Acceptable | Native | Very Low |
| **Riva ASR** | Real-time stream | ~3-4 GB | Excellent | Native | High |
| **PyTorch Whisper base.en** | ~2.55s | ~666 MB | Good | No | Low |

**Winner for voice assistant with LLM:** WhisperTRT (base.en) -- best accuracy-to-speed ratio while leaving room for LLM and TTS.

**Winner for ultra-lightweight:** Vosk -- if accuracy requirements are modest and you need maximum headroom.

---

## 2. TTS Options

### 2.1 Piper TTS (ONNX-based)

- VITS architecture, pre-optimized with ONNX
- **RTF: 0.1-0.3** (synthesizes 10s of audio in 1-3s) -- very fast
- **Memory: 150-500 MB** depending on voice/quality setting
- Supports ONNX CUDAExecutionProvider and TensorrtExecutionProvider
- Use "low" or "medium" quality models for best speed
- Available via jetson-containers (`piper-tts`)
- C++ based, avoids Python/PyTorch overhead
- **Latency (TTFB): < 200ms**

### 2.2 Kokoro-82M -- RECOMMENDED

- **82M parameters**, based on StyleTTS 2 + ISTFTNet architecture
- **#1 on HuggingFace TTS Arena** (Elo ~1400+) as of early 2025
- Quality rivals models 10-20x its size
- **Inference speed: 30-90x real-time** on Jetson Orin
- **Memory: ~300 MB** total RAM footprint (~80 MB quantized weights)
- **Latency: sub-200ms** TTFA via streaming
- Native ONNX and TensorRT support
- **8 languages, 54 voice packs** (v1.0)
- 24kHz audio output with natural prosody
- Requires external phonemizer (`espeak-ng`)
- **Limitation:** No zero-shot voice cloning

### 2.3 Coqui TTS / VITS (Standard)

- VITS via PyTorch: **RTF 0.5-0.8** (still real-time)
- **Memory: 500 MB - 1.2 GB**
- Better prosody than Piper, but heavier
- Bottleneck: CPU-bound phonemization + PyTorch CUDA context overhead
- Reasonable if LLM is small (e.g., Gemma 2B)

### 2.4 Coqui XTTS-v2

- **NOT recommended** for Orin Nano real-time use
- TTFB: **>700ms**, often 1-2 seconds
- **Memory: 2-4 GB** (half the available memory!)
- Frequently causes OOM crashes if LLM is also loaded
- Useful only for offline/batch voice cloning

### 2.5 NVIDIA Riva TTS

- Production-grade, uses FastPitch + HiFi-GAN (or Magpie-TTS)
- **TTFB: ~100-200ms** for first audio chunk
- Part of the Riva suite (shares the 5.5-7 GB budget with ASR)
- Highest quality among options listed but monopolizes memory
- Best if you're already committed to Riva for ASR

### 2.6 Bark

- **NOT viable on Orin Nano 8GB** for real-time use
- Requires ~4-6 GB VRAM just for inference
- Very slow generation (multiple seconds per sentence)
- Designed for expressive/creative audio, not real-time TTS
- Use on desktop/server GPUs only

### 2.7 TTS Comparison Summary

| Engine | RTF / Speed | TTFB | Memory | Quality | Real-time? |
|--------|-------------|------|--------|---------|------------|
| **Kokoro-82M** | 30-90x RT | <200ms | ~300 MB | Excellent | Yes |
| **Piper TTS** | 0.1-0.3 RTF | <200ms | 150-500 MB | Good | Yes |
| **Coqui VITS** | 0.5-0.8 RTF | 300-600ms | 500 MB-1.2 GB | Very Good | Yes (tight) |
| **Riva TTS** | Real-time | 100-200ms | ~3 GB (shared) | Excellent | Yes |
| **XTTS-v2** | >1.0 RTF | >700ms | 2-4 GB | Excellent | No |
| **Bark** | Very slow | Seconds | 4-6 GB | Expressive | No |

**Winner:** Kokoro-82M -- best quality-per-MB and quality-per-watt, with stunning quality from just 82M parameters.

**Runner-up:** Piper TTS -- proven, reliable, even lighter if memory is extremely tight.

---

## 3. TensorRT Optimization

### 3.1 Whisper to TensorRT

**Yes, absolutely -- this is the recommended approach.**

Two conversion paths:

#### Path A: WhisperTRT (Easy)
```bash
git clone https://github.com/NVIDIA-AI-IOT/whisper_trt
cd whisper_trt && pip install -r requirements.txt

# Auto-converts and caches TensorRT engine on first run
python3 -c "
from whisper_trt import load_trt_model
model = load_trt_model('base.en')
result = model.transcribe('audio.wav')
"
```

#### Path B: TensorRT-LLM (Advanced)
```bash
# Use Jetson container
docker pull dustynv/whisper:r36.2.0

# Build separate encoder/decoder engines
cd /opt/TensorRT-LLM/examples/whisper
python3 convert_checkpoint.py --model_name base.en --output_dir ./trt_ckpt
trtllm-build --checkpoint_dir ./trt_ckpt --output_dir ./trt_engine
```

**Expected speedups:**

| Backend | Speedup vs PyTorch | Memory Savings |
|---------|-------------------|----------------|
| Faster-Whisper | 1.9x | ~17% less |
| **WhisperTRT** | **3.0x** | **~34% less** |
| TensorRT-LLM | 3.0-3.5x | Best with PagedAttention |

### 3.2 TTS Models to TensorRT

**Yes, for ONNX-based models:**

- **Piper TTS:** Use ONNX Runtime's `TensorrtExecutionProvider` -- provides **15-20% additional speedup** over CUDA provider with lower jitter
- **Kokoro-82M:** Native ONNX/TensorRT support. Best deployed with ONNX Runtime + TensorRT EP
- **VITS models:** Can be exported to ONNX, then use TensorRT EP. Speedup typically 15-30%
- **Riva TTS:** Already uses TensorRT internally (FastPitch + HiFi-GAN engines)

### 3.3 Critical TensorRT Tips for Jetson

1. **Use FP16 precision** (not INT8) for Whisper -- INT8 degrades accuracy without careful calibration
2. **Warm-up inference** required: first run includes engine loading (3-5s)
3. **Lock clocks** before benchmarking:
   ```bash
   sudo nvpmodel -m 0    # MAXN power mode
   sudo jetson_clocks     # Lock at max frequency
   ```
4. Use pre-built Jetson wheels from NVIDIA Jetson AI Lab for ONNX Runtime (not pip defaults)

---

## 4. Wake Word Detection

### 4.1 OpenWakeWord -- RECOMMENDED

| Metric | Value |
|--------|-------|
| **CPU Usage** | ~15-25% of one core (~2-4% total system) |
| **Memory** | ~50-150 MB |
| **Model Size** | ~4 MB + embedding backbone |
| **Engine** | ONNX Runtime |
| **License** | Apache 2.0 (fully open source) |
| **Custom Words** | Yes, free local training with synthetic data |

- Can run 15-20 models simultaneously on Orin Nano
- Higher accuracy in noisy environments via synthetic training data
- Integrates with Home Assistant / Wyoming protocol

### 4.2 Picovoice Porcupine

| Metric | Value |
|--------|-------|
| **CPU Usage** | <1% total system (~2-5% of one core) |
| **Memory** | <5 MB |
| **Model Size** | ~1 MB |
| **Engine** | Proprietary C/C++ |
| **License** | Commercial (free tier available) |
| **Custom Words** | Yes, via Picovoice Console |

- Extremely lightweight -- almost invisible on system monitors
- Best when running alongside massive LLMs and every MB counts
- Commercial license required for production

### 4.3 Custom Trained Models

- Can train on-device wake word models using techniques from openWakeWord
- TensorFlow Lite / ONNX Runtime for inference
- Typical footprint: 5-50 MB depending on architecture
- Accuracy depends heavily on training data quality

### 4.4 Recommendation

**OpenWakeWord** for most Jetson Orin Nano projects:
- Free and open source
- Good accuracy
- The ~100 MB overhead is negligible on 8GB
- The Orin Nano's bottleneck is audio pipeline latency (ALSA/PulseAudio), not wake word compute

Use **Porcupine** only if on 4GB variant or extreme memory pressure.

---

## 5. Memory Management

### 5.1 Can It All Fit in 8GB?

**Yes, with the right model choices.** Here's the proven budget:

```
8192 MB Total (unified CPU+GPU memory)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  -1024 MB  OS + JetPack (headless, no GUI)
  - 150 MB  OpenWakeWord (always-on)
  - 439 MB  WhisperTRT base.en (loaded on demand)
  -3500 MB  Llama 3.2 3B INT4 (or Phi-3.5 Mini)
  - 300 MB  Kokoro-82M TTS (ONNX)
  - 500 MB  KV Cache / Context Window (~4-8k tokens)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ~5913 MB  Used
 ~2279 MB  Safety Margin / Headroom
```

**Even tighter with a 1B LLM:**
- Llama 3.2 1B or Qwen 2.5 1.5B: ~1.5-2.0 GB
- Total used: ~3.4-3.9 GB, leaving ~4.3 GB headroom

### 5.2 Memory Optimization Strategies

1. **Disable GUI (saves ~1-1.5 GB):**
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   ```

2. **NVMe swap file (essential):**
   ```bash
   sudo fallocate -l 16G /mnt/nvme/swapfile
   sudo chmod 600 /mnt/nvme/swapfile
   sudo mkswap /mnt/nvme/swapfile
   sudo swapon /mnt/nvme/swapfile
   ```
   - Handles model loading spikes without OOM kills
   - NVMe required -- SD card swap is too slow

3. **Disable ZRAM for large models:**
   - Physical NVMe swap handles 5GB+ contiguous weight blocks better

4. **Use quantized models only:**
   - LLM: INT4 (AWQ/GGUF/GPTQ) -- never FP16
   - STT: FP16 TensorRT (INT8 hurts accuracy)
   - TTS: INT8 dynamic quantization for weights, FP16 for audio head

5. **MAXN_SUPER power mode:**
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```
   Provides up to 1.7x AI performance boost (JetPack 6.1+)

### 5.3 Model Loading/Unloading Strategies

**Option A: All models resident (recommended if they fit)**
- Keep wake word + LLM always loaded
- Keep TTS always loaded (small footprint)
- Keep STT always loaded if memory allows
- Pros: No loading latency, instant response
- Cons: Tightest memory budget

**Option B: Swap STT/TTS on demand**
- Wake word + LLM always loaded
- Load STT when wake word triggers, unload after transcription
- Load TTS when LLM response ready, unload after speaking
- Pros: More headroom for LLM context
- Cons: ~1-3s loading penalty per swap (mitigated by NVMe)

**Option C: Pipeline-aware loading**
- Wake word always on
- STT loads on wake, stays loaded during conversation
- LLM stays loaded
- TTS loads after first LLM response, stays loaded
- Unload STT+TTS after conversation timeout (e.g., 30s silence)
- Pros: Best balance of responsiveness and memory
- Cons: First response in conversation has loading delay

**Recommendation:** Option A (all resident) is viable with the recommended stack. With Kokoro-82M (~300 MB) and WhisperTRT base.en (~439 MB), the STT+TTS overhead is only ~739 MB, which easily fits alongside a 3B LLM.

---

## 6. Real-World Benchmarks & Latency Expectations

### 6.1 STT Latency

| Scenario | WhisperTRT base.en | Faster-Whisper base.en | Vosk (small) |
|----------|-------------------|----------------------|--------------|
| 5s utterance | ~0.2-0.3s | ~0.3-0.5s | ~0.1s |
| 10s utterance | ~0.4-0.5s | ~0.6-0.8s | ~0.15s |
| 20s utterance | ~0.86s | ~1.30s | ~0.2s |
| **Real-time factor** | ~0.04 | ~0.065 | <0.02 |

Note: These are transcription times after audio is captured. Add ~200-500ms for Voice Activity Detection (VAD) end-of-speech detection.

### 6.2 TTS Latency

| Engine | Time-to-First-Audio | Full sentence (~20 words) | Streaming? |
|--------|--------------------|-----------------------------|-----------|
| **Kokoro-82M** | <200ms | ~100-300ms total | Yes |
| **Piper TTS** | <200ms | ~200-500ms total | Yes |
| **Coqui VITS** | 300-600ms | ~500ms-1s total | Limited |
| **Riva TTS** | 100-200ms | Real-time streaming | Yes |

### 6.3 End-to-End Voice Assistant Pipeline

Typical flow: Wake word -> STT -> LLM -> TTS -> Speaker

```
Component               Latency
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Wake word detection      ~50-100ms (always listening)
Audio capture + VAD      ~200-500ms (wait for end of speech)
STT (WhisperTRT base)    ~200-500ms (for typical 3-5s utterance)
LLM (3B INT4, first tok) ~200-400ms (time to first token)
LLM generation           ~500-2000ms (depends on response length)
TTS (Kokoro-82M TTFA)    ~100-200ms (first audio chunk)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total to first audio:    ~1.2-3.7s (from end of user speech)
Typical case:            ~1.5-2.5s
```

**Breakdown of "typical" 2s response time:**
- VAD + STT: ~0.5-0.8s
- LLM first token: ~0.3s
- TTS first audio: ~0.2s
- Overhead/pipeline: ~0.2s

This is **comparable to cloud-based voice assistants** (Alexa/Google typically respond in 1-3s), making the Orin Nano viable for a fully offline voice assistant.

### 6.4 Optimization Tips for Lowest Latency

1. **Streaming pipeline:** Start TTS as soon as first LLM tokens arrive (don't wait for full response)
2. **Warm-up all models** on boot with dummy inference to prime CUDA kernels (3-5s one-time cost)
3. **Use .en models** (English-only) for Whisper -- faster and more accurate for English
4. **VAD pre-filtering:** Use Silero VAD to only send speech segments to Whisper, reducing false triggers
5. **Sentence-level TTS:** Stream TTS sentence-by-sentence as LLM generates

---

## 7. Recommended Full Stack

### Primary Recommendation (Best Quality)

| Component | Choice | Why |
|-----------|--------|-----|
| Wake Word | **OpenWakeWord** | Free, accurate, <150 MB |
| VAD | **Silero VAD** | <5 MB, excellent accuracy |
| STT | **WhisperTRT base.en** | Best accuracy/speed, ~439 MB |
| LLM | **Llama 3.2 3B INT4** | Best reasoning at 3B, ~3.5 GB |
| TTS | **Kokoro-82M** | #1 quality/size ratio, ~300 MB |
| Runtime | JetPack 6.1+, MAXN_SUPER, headless | Max performance |

**Total memory: ~5.4 GB | Headroom: ~2.8 GB**

### Budget Recommendation (Minimum Resources)

| Component | Choice | Why |
|-----------|--------|-----|
| Wake Word | **Porcupine** | <5 MB |
| VAD | **Silero VAD** | <5 MB |
| STT | **Vosk (small)** | ~200 MB, CPU-only, streaming |
| LLM | **Llama 3.2 1B INT4** | ~1.5 GB |
| TTS | **Piper TTS (low)** | ~150 MB |
| Runtime | JetPack 6.1+, headless | |

**Total memory: ~2.9 GB | Headroom: ~5.1 GB** (room for vision models, etc.)

### Premium Recommendation (Best Quality, No Local LLM)

| Component | Choice | Why |
|-----------|--------|-----|
| Wake Word | **OpenWakeWord** | Free, accurate |
| STT + TTS | **NVIDIA Riva** | Production-grade, streaming |
| LLM | **Cloud API** (GPT-4, Claude, etc.) | Best reasoning |
| Runtime | JetPack 6.2, Riva 2.19.0 | |

**Note:** Riva uses 5.5-7 GB, leaving no room for local LLM. Pair with cloud.

---

## 8. Software & Container Resources

- **Jetson Containers:** https://github.com/dusty-nv/jetson-containers
  - Pre-built Docker images for `piper-tts`, `coqui-tts`, `whisper`, `riva`
- **Jetson AI Lab:** https://www.jetson-ai-lab.com
  - Tutorials, benchmarks, pre-built wheels
- **ONNX Runtime Jetson Wheels:** https://pypi.jetson-ai-lab.dev
  - GPU-enabled ONNX Runtime (not the pip default!)
- **WhisperTRT:** https://github.com/NVIDIA-AI-IOT/whisper_trt
- **Kokoro-82M:** Available on HuggingFace, ONNX export via `kokoro-onnx`
- **Piper TTS:** https://github.com/rhasspy/piper
- **OpenWakeWord:** https://github.com/dscripka/openWakeWord

---

*Research compiled March 2026. Performance figures are estimates based on community benchmarks and NVIDIA documentation. Actual results may vary with JetPack version, thermal conditions, and workload.*

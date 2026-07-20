# Voice Assistant Latency Research — Verified Sources

> **Date**: March 22, 2026
> **Purpose**: Ground truth latency data for Ora's client-server architecture migration
> **Methodology**: All numbers below come from published papers, official documentation, or reproducible benchmarks. Each claim includes its exact source. Where numbers could NOT be verified, this is explicitly stated.

---

## 1. Human Conversational Turn-Taking Baseline

### What is "natural" response speed?

| Metric | Value | Source |
|--------|-------|--------|
| Mean gap between conversational turns | ~200ms | Levinson & Torreira (2015), *Frontiers in Psychology* 6:731. DOI: 10.3389/fpsyg.2015.00731 |
| Cross-linguistic universality of ~200ms gap | Confirmed across 10 languages | Stivers et al. (2009), *PNAS* 106(26):10587-10592. DOI: 10.1073/pnas.0903616106. Cited by 1,991 papers. |
| Neurotypical adult turn-taking latency | ~333ms | Bell (2024), BYU ScholarsArchive, citing Zellner (1994) |
| Language production latency (encoding a new word) | >600ms | Levinson & Torreira (2015) |
| Conversational turns per day | ~1,200 | Levinson & Torreira (2015) |

**Key insight from Levinson & Torreira (2015)**: Since speech production takes >600ms but turn gaps average ~200ms, humans must **predict the end of the current speaker's turn** and begin planning their response while still listening. This overlap of comprehension and production is fundamental to human conversation.

### Nielsen's Response Time Guidelines (1993)

| Threshold | User Perception | Source |
|-----------|----------------|--------|
| <100ms | System feels **instantaneous**; direct manipulation | Nielsen (1993), *Usability Engineering*, citing Miller (1968) |
| <1,000ms | User's **flow of thought** stays uninterrupted | Nielsen (1993) |
| <10,000ms | User's **attention** stays focused | Nielsen (1993) |

Source: Nielsen, J. (1993). *Usability Engineering*. Academic Press. Also: https://www.nngroup.com/articles/response-times-3-important-limits/

Nielsen stated in 2014: "These guidelines have been the same for 46 years now."

### Voice-Specific UX Research

| Finding | Source |
|---------|--------|
| "Unnaturally long positive delay" → users assume **error occurred** | Funk et al. (2020), *AutomotiveUI '20*. DOI: 10.1145/3409120.3410651 |
| "Negative delay" (responding before user finishes) → perceived as **rude** | Funk et al. (2020) |
| Excessively long response time → **diminished user satisfaction** | Cao et al. (2025), *Int. J. Human-Computer Interaction*. DOI: 10.1080/10447318.2024.2348225 |
| Human speech indicators improve **waiting experience** in VUI | Li et al. (2025), *CHI '25*. DOI: 10.1145/3706598.3713090 |
| Natural conversational fillers **mitigate** negative effects of latency | Maslych et al. (2025), *CUI '25*. DOI: 10.1145/3719160.3736636. Cited by 18. |
| Conversational fillers improve **perception of waiting time** | Obremski et al. (2025), *ICMI '25*. DOI: 10.1145/3716553.3750792 |

---

## 2. Commercial Voice Assistant Latency

### Honest Assessment

**None of the major voice assistant vendors (Amazon, Google, Apple) have published exact end-to-end latency numbers** (wake word → first audio response) in academic papers or official documentation. Their publications focus on:
- Individual component improvements (ASR accuracy, TTS quality)
- Relative improvements ("X% faster") rather than absolute numbers
- Architecture descriptions without timing data

What follows are the verified data points that DO exist:

### Amazon Alexa

| Data Point | Value | Source |
|------------|-------|--------|
| "Quick response time" threshold used in measurement framework | 2 seconds | Mun et al. (2020), *ACM SAC '20*. DOI: 10.1145/3341105.3373990 |
| Optimized prototype with local control (NOT stock Alexa) | 0.14 seconds (140ms) | Mun & Lee (2020), *IEEE CCNC '20*. DOI: 10.1109/CCNC46108.2020.9045455 |
| Alexa Skill controlling a robot (includes full skill overhead) | ~3 seconds | Liu (2020), Virginia Tech thesis |
| Alexa Skills Kit hard timeout | 8 seconds | Amazon SKK documentation (well-known limit) |
| End-pointer audio processing window | 25ms | Maas (2018), Amazon Science Blog, "Alexa scientists address challenges of end-pointing" |
| Previous pipeline Voice Mode (GPT-3.5 backbone) | 2.8 seconds average | OpenAI (2024), "Hello GPT-4o" announcement (comparing old pipeline latency) |
| Previous pipeline Voice Mode (GPT-4 backbone) | 5.4 seconds average | OpenAI (2024), same source |

**What is NOT verified**: The commonly cited "Alexa responds in ~1-1.5 seconds" figure does not appear in any published paper we could find. Amazon treats internal latency metrics as proprietary.

### Google Assistant

| Data Point | Value | Source |
|------------|-------|--------|
| On-device RNN-T model size | ~80MB (widely reported but blog URL returned 404) | Google I/O 2019 keynote — **UNVERIFIED from primary source** |
| "10x faster" with on-device processing | Marketing claim — **UNVERIFIED from primary source** | Google I/O 2019 — blog.google URL returned 404 |
| Streaming E2E ASR architecture | RNN-T (Recurrent Neural Network Transducer) | He et al. (2018), arXiv:1811.06621. Google. |
| Conformer ASR WER (no LM) | 2.1%/4.3% on LibriSpeech test/test-other | Gulati et al. (2020), arXiv:2005.08100. Interspeech 2020. |
| On-device ASR model size target | 10M parameters | Han et al. (2020), "ContextNet", arXiv:2005.03191. Interspeech 2020. |
| Streaming ASR emission latency improvements | Verified as claimed; exact ms in PDF only | Yu et al. (2020), "Dual-mode ASR", arXiv:2010.06030. ICLR 2021. |

**What is NOT verified**: No Google paper gives end-to-end Google Assistant latency (wake word → response). All papers measure ASR-specific metrics only.

### Apple Siri

| Data Point | Value | Source |
|------------|-------|--------|
| ChipChat (Apple research prototype) full pipeline on Mac Studio M2 Ultra | **~920ms** end-to-end | Likhomanenko et al. (2025), "ChipChat", arXiv:2509.00078. **ASRU 2025 Best Demo Paper Award.** |
| ChipChat ASR latency | ~165-175ms (wait + inference) | Same paper, Table I |
| ChipChat LLM state + generation | ~576ms cumulative | Same paper, Table I |
| ChipChat TTS + vocoder | ~920ms cumulative (end-to-end) | Same paper, Table I |
| ChipChat unoptimized baseline | >4 seconds | Same paper |
| Hey Siri first-pass DNN | 5 layers × 32 hidden units (on Always-On Processor) | Apple ML Research (2017), "Hey Siri: An On-device DNN-powered Voice Trigger" |
| Hey Siri second-pass DNN | 5 layers × 192 hidden units (main processor) | Same source |
| Hey Siri audio frame size | ~10ms (0.01 sec) | Same source |
| Hey Siri input window | ~20 frames (~200ms of audio) | Same source |
| Voice trigger DNN weights | 4-bit compressed (DKM palettization) | Apple ML Research (2023), "Voice Trigger System for Siri" |
| Siri on-device TTS | Hybrid unit selection + deep/recurrent MDN | Capes et al. (2017), "Siri On-Device Deep Learning-Guided Unit Selection TTS", Interspeech 2017 |

**Important**: ChipChat (~920ms) ran a **Mixtral 8x7B** (45B params total) on a **Mac Studio M2 Ultra with 192GB RAM**. This is NOT comparable to our Jetson Orin Nano setup. But the architectural techniques (streaming pipeline, MLX optimization) are directly applicable.

### OpenAI GPT-4o (for reference)

| Data Point | Value | Source |
|------------|-------|--------|
| GPT-4o end-to-end audio response latency (minimum) | **232ms** | OpenAI (2024), "Hello GPT-4o", May 13, 2024 |
| GPT-4o end-to-end audio response latency (average) | **320ms** | Same source |
| Old Voice Mode pipeline (GPT-3.5) | 2.8s average | Same source |
| Old Voice Mode pipeline (GPT-4) | 5.4s average | Same source |

Note: GPT-4o achieves this by using a **single end-to-end multimodal model** that bypasses the STT→LLM→TTS pipeline entirely. This is not applicable to our architecture.

---

## 3. Jetson Orin Nano Benchmarks (Verified)

### LLM Inference — NVIDIA Official Benchmarks (MLC, INT4)

Source: NVIDIA Jetson AI Lab, https://www.jetson-ai-lab.com/archive/benchmarks.html
Also: NVIDIA Blog, "Jetson Orin Nano Super Boost", December 17, 2024.
Engine: MLC v0.1.4, quantization: q4f16_ft.

| Model | Params | Orin Nano Original (15W) | Orin Nano Super (25W) | Speedup |
|-------|--------|--------------------------|----------------------|---------|
| SmolLM2-1.7B | 1.7B | 41.0 tok/s | **64.5 tok/s** | 1.57x |
| Llama 3.2 3B | 3B | 27.7 tok/s | **43.07 tok/s** | 1.55x |
| Phi 3.5 mini | 3.8B | 24.7 tok/s | **38.1 tok/s** | 1.54x |
| Gemma 2 2B | 2B | 21.5 tok/s | **34.97 tok/s** | 1.63x |
| Qwen2.5 7B | 7B | 14.2 tok/s | **21.75 tok/s** | 1.53x |
| Llama 3.1 8B | 8B | 14.0 tok/s | **19.14 tok/s** | 1.37x |
| Gemma 2 9B | 9B | 7.2 tok/s | **9.21 tok/s** | 1.28x |

**For Qwen 2.5 3B (our finetuned model)**: No exact Qwen 2.5 3B benchmark exists. The closest proxy is **Llama 3.2 3B at 43.07 tok/s** (Super mode) or **Phi 3.5 3.8B at 38.1 tok/s**. Expect our Qwen 2.5 3B to fall in the **35-43 tok/s** range with MLC INT4 on Super mode. With llama.cpp (which is typically 10-20% slower than MLC), expect **~30-38 tok/s**.

### Jetson Hardware: Original vs Super (same physical board)

| Spec | Original (15W) | Super (25W, JetPack 6.1+) |
|------|-----------------|---------------------------|
| GPU clock | 635 MHz | **1020 MHz** |
| AI Performance | 40 TOPS (sparse INT8) | **67 TOPS** |
| CPU clock | 1.5 GHz | **1.7 GHz** |
| Memory bandwidth | 68 GB/s | **102 GB/s** |

Source: NVIDIA Blog, December 17, 2024.

### vLLM Benchmark Example (from NVIDIA tutorial)

Source: https://www.jetson-ai-lab.com/tutorials/genai-benchmarking/
Model: Llama-3.1-8B-Instruct W4A16, vLLM + FlashInfer, concurrency=1

| Metric | Value |
|--------|-------|
| Output throughput | 44.19 tok/s |
| Mean TTFT | **32.02 ms** |
| Median TTFT | 31.38 ms |
| P99 TTFT | 38.12 ms |
| Mean time-per-output-token | 22.61 ms |

**Caveat**: The tutorial does not specify which Jetson variant produced this output. It may be from an AGX Orin, not Orin Nano. Use with caution.

### Whisper STT on Jetson Orin Nano — NVIDIA Official

Source: `NVIDIA-AI-IOT/whisper_trt` GitHub repository. Benchmark: 20-second audio clip.

| Model | Backend | Latency (20s audio) | RTF | Memory |
|-------|---------|---------------------|-----|--------|
| tiny.en | PyTorch (openai/whisper) | 1.74s | 0.087 | 569 MB |
| tiny.en | faster-whisper (CTranslate2) | 0.85s | 0.043 | 404 MB |
| tiny.en | **whisper_trt (TensorRT)** | **0.64s** | **0.032** | 488 MB |
| base.en | PyTorch (openai/whisper) | 2.55s | 0.128 | 666 MB |
| base.en | **whisper_trt (TensorRT)** | **0.86s** | **0.043** | 439 MB |

**For a ~3 second voice command** (typical): Scale proportionally from 20s benchmark.
- whisper_trt base.en: ~0.86s × (3/20) ≈ **~130ms**
- whisper_trt tiny.en: ~0.64s × (3/20) ≈ **~96ms**
- faster-whisper tiny.en: ~0.85s × (3/20) ≈ **~128ms**

**Note**: faster-whisper base.en was listed as "Unavailable" on Jetson Orin Nano in this benchmark, suggesting a compatibility issue at the time. The `small.en` and larger models were NOT benchmarked on Orin Nano by NVIDIA.

### faster-whisper on Desktop GPU (for reference only)

Source: SYSTRAN/faster-whisper README. Hardware: RTX 3070 Ti 8GB, CUDA 12.4. Audio: 13 minutes.

| Model | Precision | Batch | Time | RTF |
|-------|-----------|-------|------|-----|
| large-v2 | fp16 | 1 | 1m03s | 0.081 |
| large-v2 | fp16 | 8 | **17s** | **0.022** |
| large-v2 | int8 | 8 | **16s** | **0.021** |

These are NOT on Jetson. Do not interpolate directly.

---

## 4. Home Assistant Voice Pipeline (Verified)

All data from official Home Assistant blogs and documentation.

### STT (Whisper) on Raspberry Pi 4

| Source | Measurement |
|--------|-------------|
| HA Blog, Year of Voice Ch. 2 (April 2023) | "voice commands can take around **7 seconds** to process with about **200 MB of RAM**" |
| HA Docs, Getting Started - Local | "On a Raspberry Pi 4, it takes around **8 seconds** to process incoming voice commands" |
| HA Blog, Voice Ch. 9 (Feb 2025) | "running Whisper on a Raspberry Pi 4 takes **at least 5 seconds**" |

### STT on Intel NUC / i5+

| Source | Measurement |
|--------|-------------|
| HA Blog, Year of Voice Ch. 2 | "An Intel Core i5 CPU or better is capable of **sub-second response times**" |
| HA Docs, Getting Started - Local | "On an Intel NUC, it is done in **under a second**" |

### Speech-to-Phrase (Constrained ASR, Feb 2025)

| Hardware | Latency | Source |
|----------|---------|--------|
| HA Green / RPi 4 | **<1 second** | HA Blog, Voice Ch. 9 (Feb 2025) |
| Raspberry Pi 5 | **150 milliseconds** | Same source ("seven times faster") |

Note: Speech-to-Phrase is a constrained recognition model (not open-ended like Whisper). It only supports a subset of Assist commands.

### Piper TTS Performance

| Hardware | Throughput | Source |
|----------|-----------|--------|
| Raspberry Pi 4, medium quality | **1.6s of audio per 1s of compute** | OHF Newsletter (May 2023); HA Blog Ch. 2; HA Docs |
| Raspberry Pi 4, medium quality | **2s of audio per 1s of compute** | HA Blog Ch. 2 (different measurement) |
| Intel Core i5 | **17s of audio per 1s of compute** | HA Blog Ch. 2 |

RTF (lower = faster):
- RPi 4: ~0.5-0.625 (generates faster than real-time)
- Intel i5: ~0.059 (17x faster than real-time)

---

## 5. Acknowledgment & Filler Patterns (Verified)

### Google Duplex (2018) — The Landmark Reference

Source: Leviathan & Matias (2018), "Google Duplex: An AI System for Accomplishing Real-World Tasks Over the Phone", Google Research Blog.

| Technique | Exact Quote | Impact |
|-----------|-------------|--------|
| Speech disfluencies ("hmm", "uh") | "added when combining widely differing sound units in the concatenative TTS or adding synthetic waits, which allows the system to signal in a natural way that it is still processing" | "conversations using these disfluencies sound more familiar and natural" (user study) |
| Latency matching | "after people say something simple, e.g., 'hello?', they expect an instant response" | Used faster, lower-confidence models for simple inputs |
| Fast approximation | "In extreme cases, we don't even wait for our RNN" | **"less than 100ms of response latency in these situations"** |
| Intentional added latency | "in some situations, we found it was actually helpful to introduce more latency" | Complex sentences feel more natural with a pause |

### Amazon Alexa Design Guide (Official, 2023)

Source: Amazon Developer Portal, "Alexa Haus" Design Guide. https://developer.amazon.com/en-US/alexa/alexa-haus/

| Guideline | Exact Quote |
|-----------|-------------|
| Varied confirmations | "Vary the quick confirmations your skill will use, such as 'Ok.' 'Got it' 'Thanks' 'noted'" |
| Progress markers | "Use progress markers like 'first', 'got it', 'almost done'" |
| Escalating error handling | "your skill should respond differently to a customer when they reach an error" |
| Be brief | "Write responses that can be read out by a human in one or two breaths" |

### Nielsen Norman Group — Earcon Research (2017)

Source: Whitenton, K. (2017), "Audio Signifiers for Voice Interaction", NNGroup.

| Sound Type | Effectiveness | Limitation |
|------------|---------------|------------|
| **Earcons** (non-verbal sounds) | Effective in "narrow, repetitive contexts" and as "generic attention getters" | "most earcons function as arbitrary sounds" — only work in task context or after repeated exposure |
| **Explicit verbal signifiers** | System verbalizes what's available | Adds to response time |
| **Implicit verbal cues** | System hints without fully articulating | Most natural feeling |

Siri-specific observation: "Siri emits a 2-tone beep after detecting its activation phrase, to signal that it is now 'listening' for a command."

### What Commercial Assistants Actually Do on Wake Word

| Assistant | Visual | Audio | Spoken Word? |
|-----------|--------|-------|-------------|
| Amazon Alexa | Blue LED ring (points toward speaker via beamforming) | Optional brief earcon ("The Bong"), disabled by default on newer devices | **No** |
| Google Home | 4 white LED dots that pulse/bounce | Silent by default (chime available in Accessibility settings) | **No** |
| Apple Siri | Multi-colored swirling orb / edge glow | Signature "di-ding" double-beep | **No** |

**Key finding: No major commercial assistant speaks an actual word on wake word detection.** All use non-verbal cues (light + optional earcon). A spoken word takes 300-800ms, which would delay the listening window.

---

## 6. Pipeline Parallelism & Optimization Techniques (Verified)

### Pipecat Framework

Source: Pipecat official documentation, https://docs.pipecat.ai

> "In most cases, the entire round-trip interaction happens between **500-800ms**, creating a natural conversation experience for the user."

### LiveKit Agents SDK

Source: LiveKit Agents documentation, https://docs.livekit.io/agents/

| Technique | Description |
|-----------|-------------|
| **Preemptive Speech Generation** | "Allows the agent to begin generating a response **before the user's end of turn is committed**. The response is based on partial transcription or early signals." |
| **Instant Connect** | "Reduces perceived connection time by capturing microphone input **before the agent connection is established**." |
| **TTS Caching** | Pre-synthesize fixed phrases (greetings, hold messages) at startup to skip TTS entirely. |
| **Concurrent hold message + tool execution** | Play "let me check that for you" while executing API call simultaneously. |

### NVIDIA Riva — Two-Pass End of Utterance

Source: NVIDIA Riva ASR Overview, https://docs.nvidia.com/deeplearning/riva/user-guide/docs/asr/asr-overview.html

> "Enables users to receive transcripts **earlier for downstream tasks (such as feeding them to LLMs)** while maintaining accuracy."

Technique: Early EOU detection (recommended 240ms `stop_history_eou`) sends an intermediate transcript to the LLM immediately, while a final EOU detection produces the accurate transcript. "The latency improvement is equal to the time difference between early and final EOU detection."

### NVIDIA Riva TTS — Streaming

Source: NVIDIA Riva TTS Overview, same docs.

> "When making a streaming request, audio chunks are returned **as soon as they are generated**, significantly reducing the latency (as measured by time to first audio) for large requests."

### OpenAI / Anthropic Prompt Caching (KV Cache Pre-fill)

| Provider | Mechanism | Impact | Source |
|----------|-----------|--------|--------|
| OpenAI | Routes requests to servers with cached prompt prefix | "reduce latency by up to **80%** and input token costs by up to **90%**" | OpenAI API docs |
| Anthropic | Caches KV representations; 5-min default TTL | Cache reads at **10% of base input token price** | Anthropic docs |

For our voice assistant: the system prompt (persona, instructions, tools) is identical across all turns. Pre-filling this as KV cache means every LLM call after the first benefits from reduced prefill time. This applies to local llama.cpp via `--prompt-cache` or manual KV cache management.

---

## 7. Revised Latency Estimates for Ora (Evidence-Based)

### What we can actually verify for Jetson Orin Nano Super (25W):

| Stage | Verified Data Point | Estimated for 3s Command |
|-------|--------------------|-----------------------|
| **STT** (whisper_trt base.en) | 0.86s for 20s audio (RTF 0.043) | **~130ms** |
| **STT** (whisper_trt tiny.en) | 0.64s for 20s audio (RTF 0.032) | **~96ms** |
| **LLM TTFT** (3B, MLC INT4) | TTFT not published for MLC on Orin Nano | **Unknown** (vLLM example shows 32ms but device unspecified) |
| **LLM generation** (Llama 3.2 3B, MLC INT4, Super) | **43.07 tok/s** | 15 tokens (~1 sentence) ≈ **~350ms** |
| **LLM generation** (estimated for Qwen 2.5 3B, llama.cpp) | ~30-38 tok/s (estimated from MLC benchmark - 10-20%) | 15 tokens ≈ **~400-500ms** |
| **TTS** (Piper, medium, RPi 4) | 1.6s audio per 1s compute (RTF ~0.6) | One 2s sentence ≈ **~1.25s** on RPi 4 |
| **TTS** (Piper, Intel i5) | 17s audio per 1s compute (RTF ~0.06) | One 2s sentence ≈ **~120ms** on i5 |
| **TTS** (Piper/Kokoro on Jetson Orin Nano GPU) | **No verified benchmark exists** | Likely between RPi 4 and i5 numbers |
| **Network** (LAN, WebSocket) | <1ms RTT typical | **~1-5ms** |

### Honest End-to-End Estimate

**What we can say with confidence**:
- STT for a 3s command: **~100-130ms** (whisper_trt on Orin Nano)
- LLM first sentence (15 tokens at ~35 tok/s): **~430ms** (plus unknown TTFT)
- TTS first sentence: **Unknown on Jetson Orin Nano GPU** (no published benchmark)
- Network: **negligible** on LAN

**What we CANNOT yet say with confidence**:
- LLM TTFT on Orin Nano (not published)
- TTS latency on Orin Nano GPU (not published for Piper or Kokoro)
- Impact of system prompt KV pre-fill on Orin Nano (not benchmarked)

**Best honest estimate**: ~700ms-1.2s from end of speech to first audio, but several components lack verified Jetson Orin Nano benchmarks. **We need to run our own benchmarks on the Jetson once set up.**

### For comparison:

| System | End-to-End | Verified? |
|--------|-----------|-----------|
| Apple ChipChat (Mac Studio M2 Ultra, 192GB) | ~920ms | Yes (ASRU 2025 paper) |
| Pipecat framework (general claim) | 500-800ms | Yes (official docs, no hardware specified) |
| OpenAI GPT-4o (cloud, single multimodal model) | 232-320ms | Yes (OpenAI announcement) |
| HA Assist on RPi 4 (Whisper + Piper) | 5-8s STT + ~1s TTS = **6-9s** | Yes (HA blog) |
| HA Assist on Intel NUC (Whisper + Piper) | <1s STT + ~120ms TTS = **~1-1.5s** | Yes (HA blog/docs) |
| Our estimate (Orin Nano, optimized pipeline) | **~700ms-1.2s** | Partially — needs own benchmarks |

---

## 8. The Acknowledgment Strategy (Evidence-Based)

Based on the verified research:

### What the evidence supports:

1. **Earcon on wake word (not a spoken word)**: All three commercial assistants use non-verbal sounds, not words. NNGroup research confirms earcons are effective in "narrow, repetitive contexts" (which wake word detection is). Playing this **within 50-100ms** is achievable since it's purely local.

2. **Filler words for processing delays**: Google Duplex proved that "hmm" and "uh" make conversations "sound more familiar and natural" (verified user study). Maslych et al. (2025, CUI) and Obremski et al. (2025, ICMI) both confirm fillers mitigate perceived latency. This is the strongest evidence we have.

3. **Adaptive timing**: Google Duplex found that simple inputs ("hello?") need **<100ms** response, while complex inputs benefit from **intentionally added latency**. Don't use the same timing for every interaction.

4. **Varied confirmations**: Amazon's Alexa Design Guide explicitly recommends varying "Ok", "Got it", "Thanks", "Noted" rather than repeating the same confirmation.

5. **Skip acknowledgment for fast responses**: No research explicitly states a threshold, but Duplex's finding that latency should "match expectations" implies: if you can respond in <300ms, just respond. Only add fillers when there's a noticeable delay.

### Pre-cached phrases to generate (evidence-based set):

**Earcons** (non-verbal, <200ms):
- Wake word confirmation chime
- Processing tone
- Success chime
- Error tone

**Short verbal acks** (~300-500ms, varied per Amazon's guideline):
- "Sure"
- "Okay"
- "Got it"
- "Hmm"
- "On it"

**Bridge phrases** (~800-1200ms, per Duplex pattern):
- "Let me check"
- "One moment"
- "Let me think about that"

**Error recovery** (per Amazon's escalating pattern):
- "Sorry, could you say that again?"
- "I didn't catch that"

---

## Sources Index

### Academic Papers (Peer-Reviewed)

| # | Citation | DOI / URL |
|---|----------|-----------|
| 1 | Stivers et al. (2009), "Universals and cultural variation in turn-taking", *PNAS* | 10.1073/pnas.0903616106 |
| 2 | Levinson & Torreira (2015), "Timing in turn-taking", *Frontiers in Psychology* | 10.3389/fpsyg.2015.00731 |
| 3 | Gulati et al. (2020), "Conformer", *Interspeech 2020* | arXiv:2005.08100 |
| 4 | Han et al. (2020), "ContextNet", *Interspeech 2020* | arXiv:2005.03191 |
| 5 | He et al. (2018), "Streaming E2E Speech Recognition for Mobile", Google | arXiv:1811.06621 |
| 6 | Yu et al. (2020), "Dual-mode ASR", *ICLR 2021* | arXiv:2010.06030 |
| 7 | Likhomanenko et al. (2025), "ChipChat", *ASRU 2025 Best Demo* | arXiv:2509.00078 |
| 8 | Mun et al. (2020), "Smart Speaker Performance Measurement Tool", *ACM SAC '20* | 10.1145/3341105.3373990 |
| 9 | Mun & Lee (2020), "Accelerating Smart Speaker Service", *IEEE CCNC '20* | 10.1109/CCNC46108.2020.9045455 |
| 10 | Funk et al. (2020), "Usable and acceptable response delays", *AutomotiveUI '20* | 10.1145/3409120.3410651 |
| 11 | Maslych et al. (2025), "Mitigating response delays with fillers", *CUI '25* | 10.1145/3719160.3736636 |
| 12 | Obremski et al. (2025), "Conversational Fillers in VR", *ICMI '25* | 10.1145/3716553.3750792 |
| 13 | Li et al. (2025), "Human speech indicators for VUI waiting", *CHI '25* | 10.1145/3706598.3713090 |
| 14 | Cao et al. (2025), "Response Time and Feedback Type", *Int. J. HCI* | 10.1080/10447318.2024.2348225 |
| 15 | Capes et al. (2017), "Siri On-Device TTS", *Interspeech 2017* | 10.21437/INTERSPEECH.2017-1798 |
| 16 | Radford et al. (2022), "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper) | arXiv:2212.04356 |
| 17 | Kim et al. (2021), "VITS", *ICML 2021* | arXiv:2106.06103 |
| 18 | Li et al. (2023), "StyleTTS 2", *NeurIPS 2023* | arXiv:2306.07691 |

### Official Documentation & Benchmarks

| # | Source | URL |
|---|--------|-----|
| 19 | NVIDIA Jetson AI Lab Benchmarks | https://www.jetson-ai-lab.com/archive/benchmarks.html |
| 20 | NVIDIA Blog: Jetson Orin Nano Super | https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/ |
| 21 | NVIDIA whisper_trt benchmarks | https://github.com/NVIDIA-AI-IOT/whisper_trt |
| 22 | faster-whisper benchmarks | https://github.com/SYSTRAN/faster-whisper |
| 23 | NVIDIA Riva ASR Overview | https://docs.nvidia.com/deeplearning/riva/user-guide/docs/asr/asr-overview.html |
| 24 | NVIDIA Riva TTS Overview | https://docs.nvidia.com/deeplearning/riva/user-guide/docs/tts/tts-overview.html |
| 25 | Pipecat documentation | https://docs.pipecat.ai |
| 26 | LiveKit Agents documentation | https://docs.livekit.io/agents/ |
| 27 | OpenAI Prompt Caching | https://platform.openai.com/docs/guides/prompt-caching |
| 28 | Anthropic Prompt Caching | https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching |

### Industry Sources

| # | Source | URL |
|---|--------|-----|
| 29 | Nielsen (1993), Response Time Guidelines | https://www.nngroup.com/articles/response-times-3-important-limits/ |
| 30 | Whitenton (2017), "Audio Signifiers for Voice Interaction", NNGroup | https://www.nngroup.com/articles/audio-signifiers-voice-interaction/ |
| 31 | Leviathan & Matias (2018), Google Duplex Blog | https://research.google/blog/google-duplex-an-ai-system-for-accomplishing-real-world-tasks-over-the-phone/ |
| 32 | OpenAI (2024), "Hello GPT-4o" | https://openai.com/index/hello-gpt-4o/ |
| 33 | Amazon Alexa Design Guide (Alexa Haus) | https://developer.amazon.com/en-US/alexa/alexa-haus/ |
| 34 | Apple ML Research: Hey Siri (2017) | https://machinelearning.apple.com/research/hey-siri |
| 35 | Apple ML Research: Voice Trigger System (2023) | https://machinelearning.apple.com/research/voice-trigger |
| 36 | Apple ML Research: ChipChat (2025) | https://machinelearning.apple.com/research/chipchat |

### Home Assistant / Open Source

| # | Source | URL |
|---|--------|-----|
| 37 | HA Blog: Year of Voice Ch. 2 (April 2023) | https://www.home-assistant.io/blog/2023/04/27/year-of-the-voice-chapter-2/ |
| 38 | HA Blog: Voice Ch. 9 — Speech-to-Phrase (Feb 2025) | https://www.home-assistant.io/blog/2025/02/13/voice-chapter-9-speech-to-phrase/ |
| 39 | HA Docs: Getting Started Local | https://www.home-assistant.io/voice_control/voice_remote_local_assistant/ |
| 40 | OHF Newsletter: Piper (May 2023) | https://building.open-home.io/piper-is-our-new-voice-for-the-open-home/ |
| 41 | Kokoro-82M Model Card | https://huggingface.co/hexgrad/Kokoro-82M |

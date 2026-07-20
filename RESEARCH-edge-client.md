# Edge Client for Voice Assistant: Research Findings

## Executive Summary

The edge client is a **thin satellite** that handles only latency-sensitive, privacy-critical, and hardware-coupled tasks: audio capture, wake word detection, audio playback, LED feedback, and network communication. All heavy computation (STT, LLM, TTS) stays on the server. This architecture is proven in production by Wyoming Satellite, Linux Voice Assistant (LVA), and commercial products like Echo/Google Home.

**Key recommendation**: Build a Python asyncio-based state machine client using `sounddevice` for audio I/O, OpenWakeWord for wake word detection, and WebSocket/TCP for server communication. Abstract hardware behind a thin HAL (Hardware Abstraction Layer) to enable portability from MacBook to Raspberry Pi to custom hardware.

---

## 1. Minimal Client Responsibilities

The client should do **exactly five things** and nothing more:

| Responsibility | Why on Client | Why NOT on Server |
|---|---|---|
| **Audio capture** | Hardware-coupled; latency-critical | Streaming raw audio wastes bandwidth, raises privacy concerns |
| **Wake word detection** | Privacy (no always-on streaming); latency (instant response) | Would require constant audio upload |
| **Audio playback** | Hardware-coupled; latency-critical for responsiveness | Server can't drive speakers directly |
| **Network communication** | Bridge between local hardware and remote intelligence | N/A |
| **LED/light feedback** | Hardware-coupled; immediate visual response needed | Latency over network would feel unresponsive |

### What stays on the server
- Speech-to-text (STT)
- Language model / intent processing
- Text-to-speech (TTS)
- Conversation state management
- Tool/function execution

### Prior art confirming this split
- **Wyoming Satellite** (now deprecated, replaced by LVA): Exactly this architecture. Client captures audio via `arecord`, runs local wake word via wyoming-openwakeword, plays responses via `aplay`. Server (Home Assistant) handles STT/LLM/TTS.
- **Linux Voice Assistant (LVA)**: Same architecture, upgraded to ESPHome protocol. Uses PulseAudio/PipeWire for audio, integrated OpenWakeWord/MicroWakeWord.
- **ESPHome voice on ESP32-S3**: Even on microcontrollers, same split -- local wake word (microWakeWord), stream audio to server for STT, receive TTS back.

---

## 2. Audio Capture

### Library Comparison

| Feature | `sounddevice` | `pyaudio` | Platform-native (ALSA `arecord`) |
|---|---|---|---|
| **API style** | Modern, Pythonic, NumPy-native | Low-level PortAudio bindings, bytes | Shell command, not a library |
| **Installation** | `pip install sounddevice` (wheels include PortAudio) | Often requires manual PortAudio install; build errors common | Pre-installed on Linux |
| **Data format** | NumPy arrays (or raw bytes via `RawInputStream`) | Raw bytes | Raw PCM to stdout |
| **Callback support** | Yes, non-blocking callbacks | Yes, callbacks | N/A (pipe stdout) |
| **Cross-platform** | macOS, Linux, Windows | macOS, Linux, Windows | Linux only |
| **Maintenance** | Active (v0.5.x, 2024) | Stable (v0.2.14, Nov 2024) | Part of ALSA, always available |
| **Raspberry Pi** | Works via PortAudio -> ALSA | Works via PortAudio -> ALSA | Native, lowest overhead |

### Recommendation: `sounddevice`

**Use `sounddevice` for the Python client.** Reasons:
1. Cleanest cross-platform API (works on MacBook today, Linux Raspberry Pi tomorrow)
2. NumPy integration is natural for feeding audio to OpenWakeWord (which expects numpy arrays or raw PCM)
3. Supports both blocking and callback-based recording
4. Can use `RawInputStream` to avoid NumPy dependency on constrained devices
5. Both `sounddevice` and `pyaudio` use PortAudio underneath, but `sounddevice` has better ergonomics

**Fallback path for embedded Linux**: On extremely constrained devices, shell out to `arecord` (ALSA) as Wyoming Satellite does. This is what `MicProcessAsyncClient` in Wyoming does -- it spawns `arecord -r 16000 -c 1 -f S16_LE -t raw` and reads from its stdout pipe.

### Audio Format for Voice

| Parameter | Value | Rationale |
|---|---|---|
| **Sample rate** | 16,000 Hz | Industry standard for speech recognition. All wake word models (OpenWakeWord, Porcupine, microWakeWord) expect 16kHz. |
| **Bit depth** | 16-bit signed LE (S16_LE) | Standard for speech. Good dynamic range without excess bandwidth. |
| **Channels** | 1 (mono) | Single channel is all that's needed for wake word + STT. Multi-mic arrays do beamforming in hardware/DSP before output. |
| **Chunk size** | 512-1024 samples (32-64ms) | OpenWakeWord processes in 80ms frames. 512 samples @ 16kHz = 32ms, accumulate 2-3 chunks per frame. |

### Microphone Selection

```python
import sounddevice as sd

# List available input devices
print(sd.query_devices())

# Select specific device by index or name
stream = sd.RawInputStream(
    samplerate=16000,
    blocksize=1024,
    dtype='int16',
    channels=1,
    device=device_index_or_name,
    callback=audio_callback,
)
```

For the client config, expose a `--mic-device` flag (name or index). Default to system default.

---

## 3. Local Wake Word Detection

### Why Wake Word MUST Stay on the Client

1. **Privacy**: Without local wake word, you must stream ALL audio to the server at ALL times. This is the #1 privacy concern users have with voice assistants.
2. **Bandwidth**: 16kHz 16-bit mono = 32 KB/sec = ~2.7 GB/day of continuous streaming. Wasteful and impractical on WiFi-constrained devices.
3. **Latency**: Local detection gives instant response. Network round-trip adds 50-200ms minimum.
4. **Reliability**: Works even if network is temporarily down -- won't miss a wake word while reconnecting.
5. **Battery** (future): On battery devices, streaming is a power drain. Wake word detection uses far less power than WiFi transmission.

### OpenWakeWord (Recommended)

| Aspect | Details |
|---|---|
| **License** | Apache 2.0 (code), CC BY-NC-SA 4.0 (pre-trained models) |
| **Architecture** | 3-stage: Melspectrogram -> Google speech embedding (shared backbone) -> Small FC classifier (~100K params) |
| **Model size** | Classifier: ~0.4 MB per wake word. Shared backbone: ~1.5-2 MB. Total: ~2-3 MB loaded |
| **RAM usage** | 20-40 MB total (Python + ONNX runtime + models) |
| **CPU (RPi 4)** | 10-17% of one core. Can run 5+ models simultaneously. |
| **CPU (RPi 5)** | <5% of one core |
| **CPU (MacBook)** | Negligible |
| **Frame size** | 80ms chunks (1,280 samples at 16kHz) |
| **Latency** | Typically detects within 0.5-1.5 seconds of wake word spoken |
| **Pre-trained words** | "alexa", "hey jarvis", "hey mycroft", "ok nabu", "hey rhasspy" |
| **Custom training** | Fully synthetic via TTS. Google Colab notebook, ~30-60 min on GPU. No real recordings needed. |
| **VAD integration** | Built-in Silero VAD option. Only runs full model when speech detected, saving CPU. |

**Usage pattern:**
```python
import openwakeword
from openwakeword.model import Model

oww_model = Model(wakeword_models=["path/to/model.tflite"])

# Feed audio in 80ms chunks (1280 samples at 16kHz)
prediction = oww_model.predict(audio_frame_int16)  
# Returns dict: {"wake_word_name": 0.0-1.0}

if prediction["my_wake_word"] > 0.5:
    # Wake word detected!
    transition_to_recording()
```

### Porcupine (Alternative)

| Aspect | Details |
|---|---|
| **License** | Proprietary. Free tier: 3 devices, 30-day model expiration. Commercial: $$$. |
| **Architecture** | Proprietary DNN, highly optimized for MCUs/DSPs |
| **RAM usage** | 18 KB - 1.4 MB (dramatically smaller than OWW) |
| **CPU** | Minimal -- runs on Cortex-M4 chips |
| **Custom training** | Instant via web console (type word, click train) |
| **Accuracy** | Excellent out-of-box accent handling |

**When to choose Porcupine over OpenWakeWord:**
- If you MUST run on bare-metal MCUs (Cortex-M4, STM32)
- If you need multi-language wake words
- If commercial licensing is acceptable

**For this project, OpenWakeWord is the clear winner**: free, open-source, performs well on RPi 4+, MacBook is trivial, and custom wake word training is straightforward.

### microWakeWord (For ESP32 Future)

If you ever target ESP32-S3 directly (not via Linux), microWakeWord is the open-source option. It's a stripped-down version designed specifically for TFLite Micro on ESP32-S3, using ~350KB RAM. But ESP32 is likely too constrained for a full Python client (see Section 6).

---

## 4. Audio Playback

### TTS Response Playback

The server runs TTS and streams audio chunks back to the client. The client must:

1. **Start playback quickly** (low latency to first audio)
2. **Handle streaming** (play chunks as they arrive, don't wait for full response)
3. **Support interruption** (new wake word during playback should stop it)

### Implementation Strategy

**Use `sounddevice` for playback too** (consistent API for both capture and playback):

```python
import sounddevice as sd
import queue
import threading

class StreamingPlayer:
    def __init__(self, sample_rate=22050, channels=1, dtype='int16'):
        self.q = queue.Queue()
        self.stream = sd.RawOutputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype=dtype,
            callback=self._callback,
            blocksize=1024,
        )
    
    def _callback(self, outdata, frames, time, status):
        try:
            data = self.q.get_nowait()
            if len(data) < len(outdata):
                outdata[:len(data)] = data
                outdata[len(data):] = b'\x00' * (len(outdata) - len(data))
            else:
                outdata[:] = data[:len(outdata)]
        except queue.Empty:
            outdata[:] = b'\x00' * len(outdata)  # silence
    
    def feed(self, audio_chunk: bytes):
        """Feed audio data as it arrives from server."""
        self.q.put(audio_chunk)
    
    def start(self):
        self.stream.start()
    
    def stop(self):
        self.stream.stop()
        # Clear queue
        while not self.q.empty():
            self.q.get_nowait()
```

**Alternative for embedded Linux**: Shell out to `aplay` as Wyoming Satellite does via `SndProcessAsyncClient`. Or use `mpv` as Linux Voice Assistant does for more format flexibility (handles MP3, FLAC, etc. from TTS).

### Streaming Playback Architecture

```
Server TTS chunks --> [Network] --> [Jitter Buffer (200-500ms)] --> [Audio Output Stream]
```

- **Jitter buffer**: Accumulate 200-500ms of audio before starting playback. This smooths network variability.
- **Start playback after first N chunks arrive**: Don't wait for the full response. 200ms of buffered audio is enough to start playing.

### Sound Effects

| Sound | When | Notes |
|---|---|---|
| Wake acknowledgement | Wake word detected | Short chime/beep. ~100-300ms. Confirms "I heard you." |
| Processing/thinking | Waiting for server response | Optional subtle sound or silence |
| Done | STT transcript received / response complete | Short tone. "I understood your command." |
| Error | Server error or timeout | Distinct from other sounds |
| Timer finished | Timer expires | Repeatable sound |

Wyoming Satellite stores these as WAV files in a `sounds/` directory and plays them via the same sound output pipeline.

### Audio Ducking / Mixing

When the wake word is detected during TTS playback:
1. **Immediately stop TTS playback** (simplest approach, used by Wyoming Satellite)
2. OR: Duck volume to 10-20%, capture new command, then resume (more complex)

**Recommendation for v1**: Just stop playback on new wake word. Ducking adds complexity for marginal benefit.

### Echo Cancellation (AEC)

If the device plays audio through speakers while the microphone is active, the mic will pick up the speaker output. Solutions:
1. **Mute mic during playback**: Wyoming Satellite does this -- mutes mic for the duration of the wake acknowledgement WAV plus a buffer. Simple and effective.
2. **Hardware AEC**: XMOS-based boards (Satellite1, ReSpeaker Lite) do AEC in hardware DSP. Best option.
3. **Software AEC**: WebRTC AEC. Wyoming Satellite integrates `webrtc-noise-gain` for noise suppression and auto-gain. Full AEC is harder in software.

**Recommendation**: Mute mic during short sound effects. For TTS playback, either mute mic entirely (no barge-in support) or rely on hardware AEC if available.

---

## 5. Client State Machine

### States

```
                    ┌─────────────────────────────┐
                    │                             │
                    v                             │
    ┌──────────────────────────┐                  │
    │  IDLE / LISTENING_FOR_WW │ ◄───────────┐    │
    │                          │             │    │
    │  - Mic active            │             │    │
    │  - Wake word engine ON   │             │    │
    │  - LED: dim/breathing    │             │    │
    └──────────┬───────────────┘             │    │
               │                             │    │
               │ Wake word detected          │    │
               v                             │    │
    ┌──────────────────────────┐             │    │
    │  RECORDING               │             │    │
    │                          │             │    │
    │  - Play "awake" sound    │             │    │
    │  - Stream audio to srv   │             │    │
    │  - LED: solid on         │             │    │
    │  - Wake word engine OFF  │             │    │
    └──────────┬───────────────┘             │    │
               │                             │    │
               │ Server signals end-of-speech│    │
               │ OR timeout (e.g. 10s)       │    │
               v                             │    │
    ┌──────────────────────────┐             │    │
    │  PROCESSING              │             │    │
    │                          │             │    │
    │  - Stop streaming audio  │             │    │
    │  - Play "done" sound     │             │    │
    │  - Wait for TTS response │             │    │
    │  - LED: pulsing          │             │    │
    └──────────┬───────────────┘             │    │
               │                             │    │
               │ TTS audio starts arriving   │    │
               v                             │    │
    ┌──────────────────────────┐             │    │
    │  PLAYING_RESPONSE        │             │    │
    │                          │             │    │
    │  - Play TTS audio        │    Playback │    │
    │  - Mic muted (or AEC)    │    done     │    │
    │  - LED: solid on         ├─────────────┘    │
    └──────────┬───────────────┘                  │
               │                                  │
               │ Wake word during playback         │
               │ (barge-in / interrupt)            │
               └──────────────────────────────────┘
```

### State Transition Table

| Current State | Event | Next State | Actions |
|---|---|---|---|
| IDLE | Wake word detected | RECORDING | Play awake sound; mute mic briefly for sound; start streaming to server; disable wake word engine; set recording timeout |
| IDLE | Server pushes announcement | PLAYING_RESPONSE | Start TTS playback |
| RECORDING | Server: voice_stopped / end-of-speech | PROCESSING | Stop streaming; play done sound |
| RECORDING | Timeout (10s no speech) | IDLE | Stop streaming; send cancel to server; re-enable wake word |
| RECORDING | Server: error | IDLE | Play error sound; re-enable wake word |
| PROCESSING | TTS audio_start from server | PLAYING_RESPONSE | Start audio playback |
| PROCESSING | Timeout (30s no response) | IDLE | Play error sound; re-enable wake word |
| PROCESSING | Server: transcript (no TTS) | IDLE | Play done sound; re-enable wake word |
| PROCESSING | Server: error | IDLE | Play error sound; re-enable wake word |
| PLAYING_RESPONSE | Playback complete | IDLE | Re-enable wake word; resume mic |
| PLAYING_RESPONSE | Wake word detected (barge-in) | RECORDING | Stop playback; start new recording cycle |
| ANY | Network disconnect | IDLE | Stop all; reconnect loop; re-enable wake word |
| ANY | Fatal error | RESTARTING | Disconnect all services; wait; restart |

### Timeout Values

| Timeout | Duration | Purpose |
|---|---|---|
| Recording max duration | 10-15 seconds | Prevent infinite recording if VAD fails |
| Processing response timeout | 30 seconds | Server might be unresponsive |
| Wake word refractory period | 2-3 seconds | Prevent double-trigger from echo/assistant voice |
| Mic mute after awake sound | Duration of WAV + 0.5s | Prevent wake sound from being captured |
| Reconnect backoff | 1s, 2s, 4s, 8s... (exponential) | Don't hammer server during outage |

### Implementation Pattern (asyncio)

The Wyoming Satellite source code reveals a clean asyncio pattern:

```python
import asyncio
from enum import Enum, auto

class ClientState(Enum):
    IDLE = auto()
    RECORDING = auto() 
    PROCESSING = auto()
    PLAYING = auto()

class VoiceClient:
    def __init__(self):
        self.state = ClientState.IDLE
        self._state_changed = asyncio.Event()
    
    async def run(self):
        """Main loop -- runs forever."""
        while True:
            if self.state == ClientState.IDLE:
                await self._idle_loop()
            elif self.state == ClientState.RECORDING:
                await self._recording_loop()
            elif self.state == ClientState.PROCESSING:
                await self._processing_loop()
            elif self.state == ClientState.PLAYING:
                await self._playing_loop()
    
    async def _idle_loop(self):
        """Feed audio to wake word engine, wait for detection."""
        # Audio callback feeds chunks to OpenWakeWord
        # On detection: self.state = ClientState.RECORDING
        pass
    
    async def _recording_loop(self):
        """Stream audio to server, wait for end-of-speech."""
        # Forward mic audio to server via websocket
        # Server sends voice_stopped -> self.state = ClientState.PROCESSING
        # Timeout -> self.state = ClientState.IDLE
        pass
```

### Key Design Insight from Wyoming Satellite

Wyoming Satellite has THREE satellite variants based on configuration:
1. **AlwaysStreamingSatellite**: Always sends audio to server (server does wake word). Simplest.
2. **VadStreamingSatellite**: Uses Silero VAD locally, only streams when speech detected. Server does wake word.
3. **WakeStreamingSatellite**: Local wake word detection, only streams after detection. Most private.

Our client should implement variant 3 (WakeStreamingSatellite pattern) as the default.

---

## 6. Future Portability

### What Makes a Client Portable

1. **Abstract audio I/O behind an interface**:
   ```python
   class AudioInput(Protocol):
       def start(self) -> None: ...
       def stop(self) -> None: ...
       def read_chunk(self) -> bytes: ...
   
   class AudioOutput(Protocol):
       def start(self) -> None: ...
       def stop(self) -> None: ...
       def write_chunk(self, data: bytes) -> None: ...
   ```
   Implementations: `SoundDeviceInput`, `AlsaProcessInput`, `PipeWireInput`

2. **Abstract LED/feedback behind an interface**:
   ```python
   class FeedbackController(Protocol):
       def set_idle(self) -> None: ...
       def set_listening(self) -> None: ...
       def set_processing(self) -> None: ...
       def set_speaking(self) -> None: ...
       def set_error(self) -> None: ...
   ```
   Implementations: `NoOpFeedback` (MacBook), `GpioLedFeedback` (RPi), `NeoPixelFeedback` (smart lamp)

3. **Abstract wake word engine behind an interface**:
   ```python
   class WakeWordEngine(Protocol):
       def process_audio(self, chunk: bytes) -> Optional[str]: ...
       def reset(self) -> None: ...
   ```
   Implementations: `OpenWakeWordEngine`, `PorcupineEngine`, `AlwaysOnEngine` (skip wake word)

4. **Configuration-driven hardware selection** (not code changes)

5. **Minimal dependencies**: Core client should only need: `asyncio`, `sounddevice` (or equivalent), `openwakeword`, `websockets`/`aiohttp`

### Platform Matrix

| Platform | Audio Stack | Wake Word | LED/Feedback | Python | Feasibility |
|---|---|---|---|---|---|
| **MacBook** | sounddevice (CoreAudio) | OpenWakeWord | Terminal output / none | CPython 3.11+ | Now -- primary dev platform |
| **Raspberry Pi 5** | sounddevice (ALSA/PipeWire) or arecord/aplay | OpenWakeWord (<5% CPU) | GPIO LEDs, NeoPixels, ReSpeaker HAT LEDs | CPython 3.11+ | Excellent. Reference embedded platform. |
| **Raspberry Pi 4** | Same as Pi 5 | OpenWakeWord (10-17% CPU) | Same | CPython 3.11+ | Excellent |
| **Raspberry Pi 3 / Zero 2 W** | arecord/aplay (ALSA direct) | OpenWakeWord (~70% CPU on Pi 3, 50-80% on Zero 2 W) | GPIO | CPython 3.11+ | Marginal -- OpenWakeWord is heavy. Consider optimizations (VAD gating). |
| **Raspberry Pi Zero (original)** | ALSA only | OpenWakeWord maxes CPU | GPIO | CPython 3.9+ | NOT recommended. Too slow. |
| **ESP32-S3** | I2S (C/C++) | microWakeWord (NOT OpenWakeWord) | GPIO/Addressable LEDs | NO Python. C/C++ or MicroPython (too slow). | Separate codebase required. Use ESPHome firmware. |

### Audio Stack Recommendations by Platform

| Platform | Recommended | Notes |
|---|---|---|
| **MacBook (dev)** | `sounddevice` (uses CoreAudio via PortAudio) | Just works. |
| **RPi 4/5 (dedicated assistant)** | `sounddevice` (uses ALSA via PortAudio) | Clean Python API. PortAudio handles ALSA complexity. |
| **RPi 4/5 (multi-purpose)** | PipeWire + `sounddevice` or PipeWire native | PipeWire is default on RPi OS Bookworm. Handles mixing, Bluetooth, etc. |
| **RPi 3/Zero 2 W** | ALSA direct (`arecord`/`aplay` subprocess) | Minimal overhead. No sound server. |
| **RPi Zero (original)** | ALSA direct | Only option. Barely enough CPU. |
| **Custom embedded Linux** | ALSA direct (in Buildroot/Yocto) | Always available. Most portable. |

### ALSA vs PulseAudio vs PipeWire Deep Dive

| | ALSA | PulseAudio | PipeWire |
|---|---|---|---|
| **Layer** | Kernel driver / base API | User-space sound server | Next-gen multimedia framework |
| **Latency** | Lowest (raw hardware access) | Moderate-high (40ms+) | Low (sub-10ms possible) |
| **CPU overhead** | Minimal | High on older Pi | Moderate, optimized |
| **Mixing** | Manual (`dmix`, hard to configure) | Automatic | Automatic, graph-based |
| **Bluetooth** | Complex (BlueALSA) | Native but buggy | Native, robust (LDAC/AAC) |
| **Portability** | Every Linux system | Declining | Increasing, default in RPi OS Bookworm |
| **Best for** | Dedicated voice-only device, ultra-constrained | Legacy systems | Modern RPi 4/5, multi-use devices |

**Strategy**: Code against `sounddevice` which uses PortAudio. PortAudio automatically uses:
- CoreAudio on macOS
- ALSA on Linux (falls through to PipeWire/PulseAudio if they provide ALSA compatibility, which they both do)

This means the same Python code works across all three Linux audio stacks without changes.

### ESP32: Why It's a Separate Codebase

ESP32-S3 is the standard for ultra-cheap voice satellites, but it's fundamentally incompatible with a Python client:

1. **No Python runtime**: ESP32 runs FreeRTOS. MicroPython exists but is too slow for real-time audio.
2. **RAM**: ESP32-S3 has 512KB SRAM + 8MB PSRAM. OpenWakeWord needs 20-40MB. 
3. **CPU**: OpenWakeWord takes "several seconds" to process one 80ms frame on ESP32-S3.
4. **Different wake word**: Must use `microWakeWord` (~350KB), not OpenWakeWord.
5. **Different audio**: I2S directly to DMA buffers, not through OS audio stack.
6. **Different networking**: ESPHome native API, not Python websockets.

**Conclusion**: If you want ESP32 support, use existing ESPHome voice firmware. Don't try to port the Python client. The Python client targets "Linux with at least RPi Zero 2 W class compute."

---

## 7. Recommended Architecture

### Component Diagram

```
┌─────────────────────────────────────────────────┐
│                  Edge Client                     │
│                                                  │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐  │
│  │ Audio    │  │ Wake Word    │  │ Audio    │  │
│  │ Capture  │──│ Engine       │  │ Playback │  │
│  │ (HAL)   │  │ (OWW)        │  │ (HAL)    │  │
│  └────┬─────┘  └──────┬───────┘  └────▲─────┘  │
│       │               │               │         │
│       │         ┌─────▼───────────┐    │         │
│       └────────►│ State Machine   │────┘         │
│                 │ (asyncio)       │              │
│                 └────────┬────────┘              │
│                          │                       │
│  ┌──────────┐   ┌───────▼────────┐              │
│  │ Feedback │   │ Network Client │              │
│  │ (LEDs)   │   │ (WebSocket)    │              │
│  └──────────┘   └───────┬────────┘              │
│                          │                       │
└──────────────────────────┼───────────────────────┘
                           │
                    ┌──────▼──────┐
                    │   Server    │
                    │ (STT/LLM/  │
                    │  TTS)      │
                    └─────────────┘
```

### Module Structure

```
voice_client/
├── __main__.py              # Entry point, CLI arg parsing
├── client.py                # State machine, main loop (asyncio)
├── config.py                # Configuration dataclass
├── audio/
│   ├── __init__.py
│   ├── capture.py           # AudioInput protocol + SoundDeviceCapture
│   ├── playback.py          # AudioOutput protocol + SoundDevicePlayback + StreamingPlayer
│   └── processing.py        # Volume multiply, optional WebRTC noise suppression
├── wake/
│   ├── __init__.py
│   ├── engine.py            # WakeWordEngine protocol
│   └── openwakeword.py      # OpenWakeWord implementation
├── network/
│   ├── __init__.py
│   ├── protocol.py          # Message types (AudioChunk, Detection, Transcript, etc.)
│   └── connection.py        # WebSocket/TCP client to server
├── feedback/
│   ├── __init__.py
│   ├── controller.py        # FeedbackController protocol
│   ├── noop.py              # No-op (MacBook, headless)
│   └── gpio.py              # GPIO LED control (RPi)
└── sounds/
    ├── awake.wav
    ├── done.wav
    └── error.wav
```

### Key Design Principles

1. **Protocol-based abstractions** (Python `Protocol` classes) for all hardware interaction
2. **asyncio throughout** -- no threads except where forced by libraries (sounddevice callbacks use a thread, but bridge to asyncio via `queue` + `loop.call_soon_threadsafe`)
3. **Configuration over code** -- switching hardware should be a config change, not a code change
4. **Graceful degradation** -- if wake word engine fails to load, fall back to push-to-talk or always-stream mode
5. **Ring buffers for audio** -- avoid memory allocation in the hot path. Pre-allocate circular buffers for audio data.
6. **Pre-roll buffer** -- keep last 500ms of audio before wake word detection so the start of the command isn't clipped when streaming to server.

### Network Protocol Considerations

Wyoming Satellite uses the Wyoming protocol (custom TCP-based event protocol). Linux Voice Assistant uses the ESPHome protocol. For a custom server, consider:

- **WebSocket**: Simple, well-supported in Python (`websockets` or `aiohttp`), works through proxies/firewalls, binary frame support for audio chunks.
- **gRPC**: More structured, bidirectional streaming, but heavier dependency.
- **Custom TCP**: Most flexible but most work. Wyoming protocol is a good reference.

**Recommendation**: Start with WebSocket. Binary frames for audio, text frames for JSON control messages. Easy to debug, easy to implement on both client and server.

---

## 8. References & Prior Art

| Project | URL | Status | Key Takeaway |
|---|---|---|---|
| Wyoming Satellite | github.com/rhasspy/wyoming-satellite | **Archived** (Jan 2026) | Best reference for state machine architecture. Clean asyncio Python. |
| Linux Voice Assistant | github.com/OHF-Voice/linux-voice-assistant | **Active** (successor to Wyoming Satellite) | Modern reference. Uses ESPHome protocol, PulseAudio, integrated OWW. |
| OpenWakeWord | github.com/dscripka/openWakeWord | **Active** | Wake word engine. Apache 2.0. |
| microWakeWord | github.com/kahrendt/microWakeWord | **Active** | For ESP32-S3 only. |
| Picovoice Porcupine | picovoice.ai | Commercial | Best for MCUs, but proprietary. |
| ESPHome Voice | esphome.io | **Active** | ESP32-S3 firmware reference. |
| openWakeWord-cpp | github.com/rhasspy/openWakeWord-cpp | Available | C++ port for potential future use. |

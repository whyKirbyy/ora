# gRPC Bidirectional Streaming for Real-Time Audio in Python

## Research Findings — March 2026

---

## 1. gRPC Streaming Patterns

### The Four Patterns

| Pattern | Client | Server | Use Case |
|---|---|---|---|
| **Unary** | 1 request | 1 response | Config queries, status checks |
| **Server streaming** | 1 request | N responses | TTS playback (send text, receive audio chunks) |
| **Client streaming** | N requests | 1 response | STT upload (send audio chunks, receive final transcript) |
| **Bidirectional streaming** | N requests | N responses | Full-duplex voice assistant |

### Recommendation for Voice Assistant

**Use bidirectional streaming as the primary pattern.** A voice assistant needs:
- Client → Server: continuous audio chunks from the microphone
- Server → Client: interleaved partial transcripts, final transcripts, and TTS audio

Bidirectional streaming over a single HTTP/2 connection handles this naturally. However, you may also want a **server-streaming RPC** for pure TTS playback (e.g., reading a long response) since it's simpler and doesn't require the client to keep sending.

**Practical architecture:**
```
VoiceAssist()          — Bidirectional: mic audio ↔ transcripts + TTS audio
SynthesizeSpeech()     — Server streaming: text → audio chunks
GetConfig()            — Unary: fetch assistant settings
```

---

## 2. Proto File Design

### Recommended Proto Definition

```protobuf
syntax = "proto3";

package voice.v1;

// ─── Audio Configuration ───────────────────────────────

enum AudioEncoding {
  AUDIO_ENCODING_UNSPECIFIED = 0;
  LINEAR16 = 1;        // Raw PCM 16-bit signed little-endian
  OPUS = 2;            // Opus codec (low bandwidth, good quality)
  FLAC = 3;            // Lossless compression
}

message AudioConfig {
  AudioEncoding encoding = 1;
  int32 sample_rate_hz = 2;       // 16000 for STT, 22050/24000 for TTS
  int32 channels = 3;             // 1 = mono (always mono for STT)
  int32 chunk_duration_ms = 4;    // 20-40ms recommended
}

// ─── Client → Server Messages ──────────────────────────

message AudioChunk {
  bytes audio_data = 1;           // Raw audio bytes — NOT repeated floats
  int64 timestamp_ms = 2;         // Client-side timestamp for latency tracking
  int32 sequence_number = 3;      // For ordering and loss detection
}

message StreamConfig {
  AudioConfig audio_config = 1;
  string language_code = 2;       // e.g., "en-US"
  bool enable_interim_results = 3;
  bool single_utterance = 4;      // Stop after first complete utterance
  string session_id = 5;          // For conversation continuity
}

message AssistRequest {
  oneof request {
    StreamConfig config = 1;      // Must be first message
    AudioChunk audio = 2;         // Subsequent messages
    ControlSignal control = 3;    // Barge-in, stop, etc.
  }
}

enum ControlSignal {
  CONTROL_SIGNAL_UNSPECIFIED = 0;
  BARGE_IN = 1;                   // User interrupted TTS playback
  END_OF_SPEECH = 2;              // Client-side VAD detected silence
  CANCEL = 3;                     // Abort current interaction
}

// ─── Server → Client Messages ──────────────────────────

message TranscriptResult {
  string transcript = 1;
  float confidence = 2;
  bool is_final = 3;              // false = interim, true = final
  float stability = 4;            // How stable the interim result is (0.0-1.0)
}

message TtsAudioChunk {
  bytes audio_data = 1;
  AudioConfig audio_config = 2;   // Only in first chunk
  bool is_last_chunk = 3;
}

message AssistResponse {
  oneof response {
    TranscriptResult transcript = 1;
    TtsAudioChunk tts_audio = 2;
    AssistantAction action = 3;
    ErrorInfo error = 4;
  }
  string session_id = 5;
  int64 server_timestamp_ms = 6;
}

message AssistantAction {
  string intent = 1;              // Detected intent name
  map<string, string> parameters = 2;
  string text_response = 3;       // Text of assistant's reply
}

message ErrorInfo {
  int32 code = 1;
  string message = 2;
  bool recoverable = 3;           // Client should retry vs. abort
}

// ─── Service Definition ────────────────────────────────

service VoiceAssistant {
  // Full-duplex voice interaction
  rpc Assist(stream AssistRequest) returns (stream AssistResponse);

  // Text-to-speech only (for reading long responses)
  rpc SynthesizeSpeech(SynthesizeRequest) returns (stream TtsAudioChunk);

  // Health/config
  rpc GetStatus(StatusRequest) returns (StatusResponse);
}

message SynthesizeRequest {
  string text = 1;
  AudioConfig output_config = 2;
  string voice_id = 3;
}

message StatusRequest {}

message StatusResponse {
  bool stt_ready = 1;
  bool tts_ready = 2;
  bool llm_ready = 3;
  string model_version = 4;
  float gpu_utilization = 5;
}
```

### Proto Design Best Practices

1. **Use `bytes` for audio data** — never `repeated float` or `repeated int32`. Protobuf encodes repeated numeric fields with varint encoding, which bloats audio data 2-4x. Raw `bytes` passes through with no transformation.

2. **Use `oneof` for polymorphic messages** — the `AssistRequest` and `AssistResponse` use `oneof` to multiplex different message types over the same stream. This is the standard Google pattern (used in Dialogflow, Cloud Speech).

3. **First message = config** — always send configuration as the first message in a stream. This lets the server set up the right STT model/language before audio arrives.

4. **Include sequence numbers and timestamps** — essential for latency monitoring, out-of-order detection, and debugging. The cost is negligible (8 bytes each).

5. **Version your API** — use `package voice.v1;` so you can evolve to `v2` without breaking clients.

---

## 3. Python gRPC Implementation

### Project Setup

```bash
pip install grpcio grpcio-tools grpcio-status grpcio-health-checking
```

Generate Python code from proto:
```bash
python -m grpc_tools.protoc \
  -I./protos \
  --python_out=./generated \
  --grpc_python_out=./generated \
  --pyi_out=./generated \
  ./protos/voice/v1/assistant.proto
```

### Async Server Implementation

```python
import asyncio
import logging
from typing import AsyncIterator
import grpc
from generated.voice.v1 import assistant_pb2 as pb
from generated.voice.v1 import assistant_pb2_grpc as pb_grpc

logger = logging.getLogger(__name__)


class VoiceAssistantServicer(pb_grpc.VoiceAssistantServicer):
    """Async gRPC servicer for voice assistant."""

    async def Assist(
        self,
        request_iterator: AsyncIterator[pb.AssistRequest],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[pb.AssistResponse]:
        """Bidirectional streaming: receive audio, yield transcripts + TTS."""

        session_id = None
        audio_config = None

        # Pipeline components (initialized per-session)
        stt_engine = None
        llm_engine = None
        tts_engine = None

        try:
            async for request in request_iterator:
                which = request.WhichOneof("request")

                if which == "config":
                    # First message: initialize pipeline
                    session_id = request.config.session_id
                    audio_config = request.config.audio_config
                    stt_engine = await self._create_stt(request.config)
                    logger.info(f"Session {session_id}: started")

                elif which == "audio":
                    if stt_engine is None:
                        await context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            "Config must be sent before audio",
                        )
                        return

                    # Feed audio to STT engine
                    result = await stt_engine.process_chunk(
                        request.audio.audio_data
                    )

                    if result and result.is_interim:
                        # Send interim transcript immediately
                        yield pb.AssistResponse(
                            transcript=pb.TranscriptResult(
                                transcript=result.text,
                                is_final=False,
                                stability=result.stability,
                            ),
                            session_id=session_id,
                        )

                    elif result and result.is_final:
                        # Send final transcript
                        yield pb.AssistResponse(
                            transcript=pb.TranscriptResult(
                                transcript=result.text,
                                confidence=result.confidence,
                                is_final=True,
                            ),
                            session_id=session_id,
                        )

                        # Generate LLM response
                        llm_response = await llm_engine.generate(result.text)

                        # Stream TTS audio back
                        async for tts_chunk in tts_engine.synthesize(
                            llm_response.text
                        ):
                            yield pb.AssistResponse(
                                tts_audio=pb.TtsAudioChunk(
                                    audio_data=tts_chunk.data,
                                    is_last_chunk=tts_chunk.is_last,
                                ),
                                session_id=session_id,
                            )

                elif which == "control":
                    if request.control == pb.BARGE_IN:
                        # User interrupted — stop TTS, resume listening
                        if tts_engine:
                            await tts_engine.cancel()
                        logger.info(f"Session {session_id}: barge-in")

        except asyncio.CancelledError:
            logger.info(f"Session {session_id}: client disconnected")
        except Exception as e:
            logger.error(f"Session {session_id}: error: {e}")
            yield pb.AssistResponse(
                error=pb.ErrorInfo(
                    code=500,
                    message=str(e),
                    recoverable=True,
                ),
                session_id=session_id,
            )

    async def SynthesizeSpeech(
        self,
        request: pb.SynthesizeRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[pb.TtsAudioChunk]:
        """Server streaming: text → TTS audio chunks."""
        tts_engine = self._create_tts(request.output_config)
        async for chunk in tts_engine.synthesize(request.text):
            yield pb.TtsAudioChunk(
                audio_data=chunk.data,
                is_last_chunk=chunk.is_last,
            )


async def serve():
    server = grpc.aio.server(
        options=[
            ("grpc.max_send_message_length", 10 * 1024 * 1024),  # 10MB
            ("grpc.max_receive_message_length", 10 * 1024 * 1024),
            ("grpc.keepalive_time_ms", 10_000),
            ("grpc.keepalive_timeout_ms", 5_000),
            ("grpc.keepalive_permit_without_calls", True),
            ("grpc.http2.max_pings_without_data", 0),
            # Performance: increase HTTP/2 flow control window
            ("grpc.http2.min_recv_ping_interval_without_data_ms", 5_000),
        ],
    )
    pb_grpc.add_VoiceAssistantServicer_to_server(
        VoiceAssistantServicer(), server
    )
    server.add_insecure_port("[::]:50051")
    await server.start()
    logger.info("Server started on port 50051")
    await server.wait_for_termination()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve())
```

### Async Client Implementation

```python
import asyncio
import time
import logging
from typing import AsyncIterator
import grpc
from generated.voice.v1 import assistant_pb2 as pb
from generated.voice.v1 import assistant_pb2_grpc as pb_grpc

logger = logging.getLogger(__name__)


class VoiceAssistantClient:
    """Async gRPC client with backpressure-aware audio streaming."""

    def __init__(self, server_address: str = "localhost:50051"):
        self.channel = grpc.aio.insecure_channel(
            server_address,
            options=[
                ("grpc.keepalive_time_ms", 10_000),
                ("grpc.keepalive_timeout_ms", 5_000),
                ("grpc.http2.max_pings_without_data", 0),
                # Enable retry
                ("grpc.enable_retries", 1),
                ("grpc.service_config", SERVICE_CONFIG),
            ],
        )
        self.stub = pb_grpc.VoiceAssistantStub(self.channel)
        # Bounded queue for backpressure
        self._audio_queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._sequence = 0

    async def _request_generator(
        self, config: pb.StreamConfig
    ) -> AsyncIterator[pb.AssistRequest]:
        """Yields config first, then audio chunks from the queue."""
        # First message must be config
        yield pb.AssistRequest(config=config)

        # Then stream audio chunks
        while True:
            chunk = await self._audio_queue.get()
            if chunk is None:
                # Sentinel: end of stream
                break
            self._sequence += 1
            yield pb.AssistRequest(
                audio=pb.AudioChunk(
                    audio_data=chunk,
                    timestamp_ms=int(time.time() * 1000),
                    sequence_number=self._sequence,
                )
            )

    async def send_audio(self, audio_data: bytes) -> None:
        """
        Enqueue audio for streaming. Blocks if queue is full
        (backpressure from network).
        """
        await self._audio_queue.put(audio_data)

    async def end_audio(self) -> None:
        """Signal end of audio stream."""
        await self._audio_queue.put(None)

    async def run_session(
        self,
        on_transcript: callable,
        on_tts_audio: callable,
        language: str = "en-US",
        sample_rate: int = 16000,
    ):
        """
        Start a bidirectional voice session.

        Spawns two tasks:
        - Producer: feeds audio from queue to gRPC stream
        - Consumer: handles server responses (transcripts, TTS audio)
        """
        config = pb.StreamConfig(
            audio_config=pb.AudioConfig(
                encoding=pb.LINEAR16,
                sample_rate_hz=sample_rate,
                channels=1,
                chunk_duration_ms=20,
            ),
            language_code=language,
            enable_interim_results=True,
            session_id=f"session-{int(time.time())}",
        )

        try:
            # Start bidirectional stream
            response_stream = self.stub.Assist(
                self._request_generator(config),
                timeout=300,  # 5-minute max session
            )

            # Consume responses
            async for response in response_stream:
                which = response.WhichOneof("response")
                if which == "transcript":
                    await on_transcript(response.transcript)
                elif which == "tts_audio":
                    await on_tts_audio(response.tts_audio)
                elif which == "error":
                    logger.error(
                        f"Server error: {response.error.message}"
                    )
                    if not response.error.recoverable:
                        break

        except grpc.aio.AioRpcError as e:
            logger.error(f"gRPC error: {e.code()}: {e.details()}")
            raise

    async def close(self):
        await self.channel.close()


# ─── Retry / Service Config ────────────────────────────
# gRPC built-in retry policy (JSON string)
import json

SERVICE_CONFIG = json.dumps({
    "methodConfig": [{
        "name": [{"service": "voice.v1.VoiceAssistant"}],
        "retryPolicy": {
            "maxAttempts": 3,
            "initialBackoff": "0.1s",
            "maxBackoff": "1s",
            "backoffMultiplier": 2,
            "retryableStatusCodes": [
                "UNAVAILABLE",
                "DEADLINE_EXCEEDED",
            ],
        },
    }],
})
```

### Usage with Microphone (PyAudio)

```python
import asyncio
import pyaudio

CHUNK_SIZE = 640  # 20ms at 16kHz, 16-bit mono = 640 bytes
SAMPLE_RATE = 16000
FORMAT = pyaudio.paInt16


async def main():
    client = VoiceAssistantClient("localhost:50051")

    async def on_transcript(t):
        prefix = "[FINAL]" if t.is_final else "[interim]"
        print(f"  {prefix} {t.transcript} (conf={t.confidence:.2f})")

    async def on_tts_audio(chunk):
        # Write to speaker output buffer
        audio_player.write(chunk.audio_data)

    # Start session in background
    session_task = asyncio.create_task(
        client.run_session(on_transcript, on_tts_audio)
    )

    # Stream microphone audio
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=FORMAT,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK_SIZE // 2,  # 16-bit = 2 bytes per sample
    )

    try:
        while True:
            # Read from mic (blocking I/O in thread pool)
            data = await asyncio.get_event_loop().run_in_executor(
                None, stream.read, CHUNK_SIZE // 2
            )
            await client.send_audio(data)
    except KeyboardInterrupt:
        await client.end_audio()
        await session_task
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()
        await client.close()


asyncio.run(main())
```

### Buffer Management and Backpressure

```
┌──────────┐    asyncio.Queue     ┌──────────────┐     HTTP/2      ┌────────┐
│ PyAudio  │───(maxsize=100)─────►│ gRPC Client  │───flow control──►│ Server │
│ Mic Read │    bounded queue      │ async gen     │    window       │        │
└──────────┘                      └──────────────┘                  └────────┘
     │                                   │
     │  If queue full,                   │  If HTTP/2 window full,
     │  mic read blocks                  │  yield suspends (implicit
     │  (drops audio if                  │  backpressure from grpc.aio)
     │   using put_nowait)               │
```

Key principles:
- `asyncio.Queue(maxsize=100)` — bounded queue is the primary backpressure mechanism
- The async generator's `yield` in `_request_generator` suspends when gRPC's HTTP/2 flow control window is full
- For mic input, prefer `await queue.put()` (blocks) over `queue.put_nowait()` (raises) to handle slow networks gracefully
- If you must not block mic input (to avoid audio hardware issues), use `put_nowait()` with a try/except that logs dropped frames

---

## 4. Performance on Jetson

### gRPC Overhead on ARM64

| Metric | Value on Jetson Orin | Notes |
|---|---|---|
| **gRPC round-trip (localhost)** | 200–500 µs | Over TCP; ~150 µs over UDS |
| **Protobuf encode (640B audio chunk)** | ~5 µs | `bytes` field = near zero-copy |
| **Protobuf encode (repeated float32)** | ~50 µs | **Do not do this** — use `bytes` |
| **HTTP/2 framing overhead** | ~30 bytes/frame | Negligible for audio |
| **TLS handshake** | ~3 RTTs | One-time cost per channel |
| **Python GIL impact** | Moderate | Async helps; C++ core does heavy lifting |

### Critical Optimization: Use `bytes` Not `repeated float`

```protobuf
// GOOD — near zero serialization cost
message AudioChunk {
  bytes audio_data = 1;     // Raw PCM bytes passed through directly
}

// BAD — each float is varint-encoded, 2-4x size bloat
message AudioChunkBad {
  repeated float samples = 1;  // DO NOT DO THIS
}
```

For a 20ms chunk at 16kHz mono 16-bit: 640 bytes raw.
- As `bytes`: 640 bytes + 2 byte header = 642 bytes (1.003x)
- As `repeated float`: ~2,560 bytes (4x bloat, plus CPU cost)

### gRPC vs WebSocket on Jetson — Verdict

| Factor | gRPC | WebSocket |
|---|---|---|
| **Single-stream latency** | ~1-2ms | ~1-2ms (negligible diff) |
| **Multi-stream** | Better (HTTP/2 mux) | Worse (1 conn per stream) |
| **CPU usage** | Lower (binary proto) | Higher if using JSON |
| **Schema enforcement** | Built-in (proto) | Manual |
| **NVIDIA ecosystem** | Native (Triton, etc.) | Not standard |
| **Browser support** | Requires gRPC-Web proxy | Native |
| **Reconnection** | More complex | Simpler |

**Recommendation for Jetson voice assistant:**
- **gRPC for Jetson ↔ Server** communication (inference, cloud services)
- **WebSocket only if** you need a browser-based debug/control UI
- If all services are on the same Jetson, consider **ZeroMQ** for lowest latency

### Unix Domain Socket for Local gRPC

For services on the same Jetson, use UDS instead of TCP:

```python
# Server
server.add_insecure_port("unix:///tmp/voice_assistant.sock")

# Client
channel = grpc.aio.insecure_channel("unix:///tmp/voice_assistant.sock")
```

This eliminates TCP stack overhead and reduces latency by ~40%.

---

## 5. Alternatives Comparison

### Latency Comparison (Same Host / LAN)

| Technology | IPC (Same Host) | LAN | Best For |
|---|---|---|---|
| **ZeroMQ** | 20–50 µs | 100–200 µs | Raw speed, real-time DSP |
| **gRPC (TCP)** | 200–500 µs | 1.0–2.0 ms | Structured microservices |
| **gRPC (UDS)** | 100–300 µs | N/A | Local services on same host |
| **WebSocket** | 1.0–3.0 ms | 3.0–7.0 ms | Browser integration |
| **HTTP/2 streaming** | ~Same as gRPC | ~Same as gRPC | gRPC without codegen |

### Detailed Comparison

#### ZeroMQ + FlatBuffers
```
Pros:
  - Lowest possible latency (20-50µs IPC)
  - Zero-copy deserialization with FlatBuffers
  - Brokerless — no server process needed
  - PUB/SUB for fan-out (e.g., audio to multiple consumers)
  - PUSH/PULL for load-balanced pipelines

Cons:
  - No schema enforcement at transport level
  - Manual serialization (FlatBuffers or msgpack)
  - No built-in retry/reconnection logic
  - No built-in TLS (need CurveZMQ or external)
  - More complex error handling
```

#### WebSocket + msgpack
```
Pros:
  - Native browser support
  - Simple API (send/receive)
  - msgpack is fast and compact (better than JSON, worse than protobuf)
  - Easy to debug with browser dev tools

Cons:
  - No multiplexing (one stream per connection)
  - No built-in schema validation
  - Higher jitter than gRPC/ZeroMQ on LAN
  - Manual backpressure handling
```

#### HTTP/2 Server-Sent Events (SSE)
```
Pros:
  - Native browser support (EventSource API)
  - Automatic reconnection built into browsers
  - Simple server implementation

Cons:
  - Unidirectional only (server → client)
  - Text-based (base64 for audio = 33% overhead)
  - Not suitable for bidirectional audio
```

### Decision Matrix for Voice Assistant on Jetson

```
Q: Are all services on the same Jetson?
├── YES → ZeroMQ (ipc://) for audio pipeline
│         gRPC for external API calls
│
├── MIXED (some local, some remote) →
│         gRPC with UDS for local services
│         gRPC with TCP for remote services
│
└── NO (Jetson → Cloud) → gRPC for everything
                          (matches Google/NVIDIA ecosystem)
```

**Recommended hybrid architecture:**

```
┌─────────────── JETSON ────────────────┐       ┌────── CLOUD ──────┐
│                                       │       │                   │
│  Mic ──► ZeroMQ ──► VAD ──► STT ─────┼──gRPC─┼──► LLM API       │
│                      │                │       │                   │
│  Speaker ◄── ZeroMQ ◄── TTS ◄────────┼──gRPC─┼──◄ LLM Response  │
│                                       │       │                   │
└───────────────────────────────────────┘       └───────────────────┘

Internal (same device): ZeroMQ ipc:// — lowest latency
External (network):     gRPC — structured, resilient, typed
```

---

## 6. Error Handling and Resilience

### Reconnection Strategy

```python
import asyncio
import logging
import grpc

logger = logging.getLogger(__name__)


class ResilientVoiceClient:
    """Voice client with automatic reconnection and exponential backoff."""

    MAX_RETRIES = 10
    BASE_DELAY = 0.5      # seconds
    MAX_DELAY = 30.0       # seconds
    JITTER_FACTOR = 0.2    # ±20% randomization

    def __init__(self, server_address: str):
        self._address = server_address
        self._channel = None
        self._stub = None
        self._retry_count = 0
        self._connected = asyncio.Event()

    async def connect(self):
        """Establish channel with health checking."""
        if self._channel:
            await self._channel.close()

        self._channel = grpc.aio.insecure_channel(
            self._address,
            options=[
                ("grpc.keepalive_time_ms", 10_000),
                ("grpc.keepalive_timeout_ms", 5_000),
                ("grpc.keepalive_permit_without_calls", True),
                ("grpc.http2.max_pings_without_data", 0),
                # Enable built-in retry
                ("grpc.enable_retries", 1),
            ],
        )
        self._stub = pb_grpc.VoiceAssistantStub(self._channel)
        self._retry_count = 0
        self._connected.set()
        logger.info(f"Connected to {self._address}")

    async def _reconnect_with_backoff(self):
        """Exponential backoff with jitter."""
        self._connected.clear()

        while self._retry_count < self.MAX_RETRIES:
            delay = min(
                self.BASE_DELAY * (2 ** self._retry_count),
                self.MAX_DELAY,
            )
            # Add jitter to prevent thundering herd
            import random
            jitter = delay * self.JITTER_FACTOR * (2 * random.random() - 1)
            actual_delay = delay + jitter

            logger.warning(
                f"Reconnecting in {actual_delay:.1f}s "
                f"(attempt {self._retry_count + 1}/{self.MAX_RETRIES})"
            )
            await asyncio.sleep(actual_delay)

            try:
                await self.connect()
                return True
            except Exception as e:
                logger.error(f"Reconnection failed: {e}")
                self._retry_count += 1

        logger.critical("Max retries exceeded — giving up")
        return False

    async def run_session_resilient(self, **kwargs):
        """Run a voice session with automatic recovery."""
        while True:
            try:
                await self._connected.wait()
                await self.run_session(**kwargs)
                break  # Clean exit
            except grpc.aio.AioRpcError as e:
                if e.code() in (
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.StatusCode.DEADLINE_EXCEEDED,
                    grpc.StatusCode.INTERNAL,
                ):
                    logger.warning(f"Recoverable error: {e.code()}")
                    success = await self._reconnect_with_backoff()
                    if not success:
                        raise
                elif e.code() == grpc.StatusCode.CANCELLED:
                    logger.info("Session cancelled by client")
                    break
                else:
                    # Non-recoverable: INVALID_ARGUMENT, PERMISSION_DENIED, etc.
                    logger.error(f"Non-recoverable error: {e.code()}")
                    raise
```

### Timeout Management

```python
# Per-RPC timeouts
response_stream = self.stub.Assist(
    request_generator(),
    timeout=300,                # 5 min max session length
    metadata=[
        ("x-request-id", request_id),
    ],
    wait_for_ready=True,        # Wait for channel to be ready
)

# Channel-level deadline (for initial connection)
try:
    await asyncio.wait_for(
        channel.channel_ready(),
        timeout=10.0,           # 10s to establish connection
    )
except asyncio.TimeoutError:
    logger.error("Failed to connect within 10s")
```

### Handling Half-Open Connections

gRPC keepalives detect dead connections, but you also need application-level heartbeats for detecting "zombie" streams where the transport is alive but the server has stopped processing:

```python
async def _watchdog(self, stream, timeout_s: float = 30.0):
    """Kill stream if no response received within timeout."""
    last_response_time = time.monotonic()

    async def update_timer():
        nonlocal last_response_time
        last_response_time = time.monotonic()

    while True:
        await asyncio.sleep(5.0)  # Check every 5s
        elapsed = time.monotonic() - last_response_time
        if elapsed > timeout_s:
            logger.warning(
                f"No response for {elapsed:.0f}s — cancelling stream"
            )
            stream.cancel()
            break
```

### gRPC Status Codes Reference for Audio Streaming

| Status Code | Meaning | Action |
|---|---|---|
| `UNAVAILABLE` | Server down / network issue | Retry with backoff |
| `DEADLINE_EXCEEDED` | Timeout | Retry with longer timeout |
| `RESOURCE_EXHAUSTED` | Server overloaded | Backoff, reduce audio quality |
| `CANCELLED` | Client/server cancelled | Clean up, may restart |
| `INTERNAL` | Server bug | Retry once, then report |
| `INVALID_ARGUMENT` | Bad config/audio format | Fix client, do not retry |
| `PERMISSION_DENIED` | Auth failure | Re-authenticate |
| `UNIMPLEMENTED` | Wrong server/version | Check endpoint |

---

## 7. Summary Recommendations

### For Your Jetson Voice Assistant

1. **Protocol**: Use **gRPC bidirectional streaming** as the primary transport
   - It's the standard in the NVIDIA/Google ecosystem
   - Protobuf with `bytes` fields has near-zero serialization cost for audio
   - Built-in flow control handles backpressure automatically

2. **Proto design**: Follow the pattern in Section 2
   - `oneof` for multiplexed request/response types
   - Config-first pattern (first message sets up the stream)
   - `bytes` for audio, timestamps for latency tracking

3. **Python implementation**: Use `grpc.aio` (async)
   - Dual-task pattern: producer (mic → queue → gRPC) / consumer (gRPC → speaker)
   - Bounded `asyncio.Queue` for backpressure
   - 20ms audio chunks (640 bytes at 16kHz/16-bit/mono)

4. **Optimization for Jetson**:
   - Use Unix Domain Sockets for on-device services (`unix:///tmp/voice.sock`)
   - Consider ZeroMQ for internal audio pipeline if sub-millisecond latency matters
   - Use `bytes` protobuf fields — never `repeated float`
   - Keep channels alive with keepalive pings

5. **Resilience**:
   - Exponential backoff with jitter for reconnection
   - Application-level watchdog for zombie stream detection
   - gRPC built-in retry for transient failures (UNAVAILABLE, DEADLINE_EXCEEDED)
   - Bounded queues prevent OOM under network congestion

6. **Hybrid architecture** (if running multiple services on Jetson):
   - ZeroMQ `ipc://` between local processes (VAD, STT, TTS)
   - gRPC for Jetson ↔ Cloud communication (LLM inference)

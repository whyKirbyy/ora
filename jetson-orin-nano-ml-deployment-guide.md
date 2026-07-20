# Deploying ML Inference Services on NVIDIA Jetson Orin Nano (Containers)

Comprehensive research findings with specific recommendations for a voice assistant server.

---

## 1. NVIDIA L4T Container Ecosystem

### The 2024-2025 Shift: Unified Container Images

Starting with **JetPack 6.0 (L4T 36.3)**, NVIDIA deprecated the standalone `l4t-pytorch` image. PyTorch containers are now unified across Jetson (iGPU) and desktop (dGPU) under a single NGC repository with the `igpu` suffix.

**Current container images (JetPack 6.x):**

| Image | Tag Example | Use Case |
|-------|------------|----------|
| **PyTorch (unified)** | `nvcr.io/nvidia/pytorch:24.09-py3-igpu` | ML training/inference with PyTorch |
| **JetPack SDK** | `nvcr.io/nvidia/l4t-jetpack:r36.4.0` | Full SDK (CUDA + cuDNN + TensorRT + VPI) |
| **L4T Base** | `nvcr.io/nvidia/l4t-base:r36.4.0` | Minimal base for custom images |
| **L4T CUDA** | `nvcr.io/nvidia/l4t-cuda:12.6.x-runtime` | CUDA-only runtime |
| **L4T ML** | `nvcr.io/nvidia/l4t-ml:r36.2.0-py3` | Full ML stack (TF + PyTorch + Jupyter) |

**Version mapping:**

| Component | JetPack 6.0 (L4T 36.3) | JetPack 6.1 (L4T 36.4) |
|-----------|------------------------|------------------------|
| CUDA | 12.2 | 12.6 |
| TensorRT | 8.6.2 | 10.3 |
| PyTorch NGC | `24.05-py3-igpu` | `24.11-py3-igpu` |

### jetson-containers Project

The **[dusty-nv/jetson-containers](https://github.com/dusty-nv/jetson-containers)** repository is the recommended way to build modular stacks. It provides pre-built containers and "recipes" for:
- `whisper`, `faster-whisper`, `whisper_trt`
- `piper` (TTS), `chatterbox` (voice cloning)
- `nano_llm`, `mlc-llm`
- `onnxruntime`, `tensorrt`
- `wyoming-whisper`, `wyoming-piper`, `wyoming-openwakeword`

```bash
git clone https://github.com/dusty-nv/jetson-containers
bash jetson-containers/install.sh
```

### Recommendation for Voice Assistant

Use `l4t-jetpack:r36.4.0` as the base if building custom images. For voice-specific pipelines, use the `jetson-containers` project directly — it has pre-optimized containers for Whisper, Piper, and wake-word detection.

---

## 2. Docker on Jetson

### nvidia-container-runtime Setup

```bash
# Install Docker if missing (JetPack 6 may not pre-install it)
sudo apt install docker.io -y
sudo systemctl enable --now docker
sudo usermod -aG docker $USER

# Install NVIDIA Container Toolkit
sudo apt install -y nvidia-container-toolkit

# Configure Docker runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Resulting `/etc/docker/daemon.json`:
```json
{
    "default-runtime": "nvidia",
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    },
    "data-root": "/mnt/nvme/docker"
}
```

**Critical notes:**
- Set `"default-runtime": "nvidia"` to avoid passing `--runtime nvidia` every time
- Move `data-root` to NVMe SSD — L4T images are 5-15GB each and will fill SD cards
- Use `--runtime nvidia`, **not** `--gpus all` — the latter fails on Jetson's iGPU

### GPU Access Verification

```bash
# Verify GPU access (nvidia-smi does NOT work on Jetson)
docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-base:r36.4.0 \
  python3 -c "import subprocess; print(subprocess.check_output(['cat', '/proc/device-tree/model']).decode())"
```

### Memory Configuration

The Orin Nano has **unified memory** — 8GB shared between CPU and GPU. There is no separate VRAM.

| Setting | Recommendation | Why |
|---------|---------------|-----|
| **Container memory limit** | `6G` max | Leave 2GB for OS + JetPack services |
| **`shm_size`** | `2gb` | Default 64MB causes OOM in ML frameworks |
| **Swap** | 4-8GB on NVMe | Safety net; never rely on it for performance |
| **ZRAM** | Keep enabled | JetPack default; provides compressed swap |
| **GUI** | Disable | `sudo systemctl set-default multi-user.target` saves ~500MB |

### Networking Modes

| Mode | Latency | Use Case |
|------|---------|----------|
| **`host`** | Lowest (~0 overhead) | Single-service or tightly coupled services |
| **`bridge`** | +1-3ms per hop | Multi-tenant or security isolation needed |
| **Shared `/dev/shm`** | Near-zero for data | Passing audio buffers between containers |

**Recommendation:** Use `network_mode: "host"` for the voice assistant. The ~2ms bridge overhead is meaningful for real-time audio.

---

## 3. Deployment Strategies

### Docker Compose for Voice Assistant

```yaml
version: "3.8"

services:
  voice-assistant:
    image: your-registry/voice-assistant:latest
    runtime: nvidia
    network_mode: "host"
    shm_size: '2gb'
    deploy:
      resources:
        limits:
          memory: 6G
        reservations:
          devices:
            - driver: nvidia
              capabilities: [gpu]
    volumes:
      - /mnt/nvme/models:/models:ro
      - /dev/snd:/dev/snd           # Audio device access
      - /run/jtop.sock:/run/jtop.sock  # Monitoring
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - PULSE_SERVER=unix:/run/pulse/native
    devices:
      - /dev/snd
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 120s  # TensorRT engine build takes time
```

### Single Container vs. Microservices on 8GB

**Strong recommendation: Single container for 8GB devices.**

| Approach | RAM Overhead | Pros | Cons |
|----------|-------------|------|------|
| **Single container** | ~200MB base | Shared memory space, no IPC overhead, simpler | Monolithic, harder to update pieces |
| **2-3 microservices** | ~500-800MB base | Independent scaling, separate logs | IPC latency, memory duplication |
| **Full microservices** | 1-2GB+ base | Clean separation | Not viable on 8GB |

For a voice assistant on 8GB, use a **single container** with internal threading/asyncio to manage ASR, LLM, and TTS as coroutines or threads within one process. Every extra container costs ~200-300MB of overhead you cannot afford.

### Memory Budget for Voice Assistant (8GB)

```
Total:                          8,192 MB
- OS + JetPack headless:       -1,500 MB
- Docker runtime overhead:       -300 MB
- Swap/ZRAM buffer:              -200 MB
= Available for your app:      6,192 MB

Allocation:
- Whisper small (TRT, FP16):   ~1,000 MB
- Wake word (openwakeword):      ~100 MB
- Piper TTS:                     ~300 MB
- Audio buffers + preprocessing:  ~200 MB
- Application code + Python:     ~400 MB
= Used:                        ~2,000 MB
= Remaining headroom:          ~4,192 MB (available for LLM or larger models)
```

### Systemd Integration

```ini
# /etc/systemd/system/voice-assistant.service
[Unit]
Description=Voice Assistant Container
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=simple
Restart=always
RestartSec=10
WorkingDirectory=/opt/voice-assistant
ExecStartPre=/usr/bin/docker compose pull
ExecStart=/usr/bin/docker compose up --remove-orphans
ExecStop=/usr/bin/docker compose down
TimeoutStartSec=300
TimeoutStopSec=30

# Power mode setup
ExecStartPre=/usr/sbin/nvpmodel -m 0
ExecStartPre=/usr/bin/jetson_clocks

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-assistant.service
sudo systemctl start voice-assistant.service
```

---

## 4. Model Serving Frameworks

### Option A: Triton Inference Server (Conditional Recommendation)

**Viable on 8GB but only for lightweight vision/audio models, not LLMs.**

| Aspect | Detail |
|--------|--------|
| Base overhead | 500MB - 1GB |
| Best backend | TensorRT only (avoid Python backend) |
| Key setting | `model_control_mode: EXPLICIT` |
| Instance groups | `count: 1` (multi-instance causes OOM) |

**Optimization for 8GB:**
- Use the **Triton C API** instead of gRPC/HTTP server to save several hundred MB
- Load only the TensorRT backend
- Avoid the Python backend entirely (heavy overhead)

**Verdict for voice assistant:** Probably overkill. Triton's value is multi-model orchestration and dynamic batching, neither of which matter for a single-user voice assistant.

### Option B: Custom FastAPI + ONNX Runtime with TensorRT EP (Recommended)

This is the **recommended approach** for a voice assistant on 8GB.

```python
import onnxruntime as ort
import numpy as np
from fastapi import FastAPI
import uvicorn
import os

app = FastAPI()

# TensorRT Execution Provider with engine caching
cache_path = "./trt_cache"
os.makedirs(cache_path, exist_ok=True)

providers = [
    ('TensorrtExecutionProvider', {
        'device_id': 0,
        'trt_fp16_enable': True,
        'trt_engine_cache_enable': True,
        'trt_engine_cache_path': cache_path,
        'trt_max_workspace_size': 2147483648,  # 2GB
    }),
    'CUDAExecutionProvider',    # Fallback for unsupported ops
    'CPUExecutionProvider'      # Final fallback
]

session = ort.InferenceSession("model.onnx", providers=providers)

# Warm-up inference (critical for TRT engine build)
input_meta = session.get_inputs()[0]
dummy = np.random.randn(*[s if isinstance(s, int) else 1
                          for s in input_meta.shape]).astype(np.float32)
session.run(None, {input_meta.name: dummy})

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(data: dict):
    input_tensor = np.array(data["input"], dtype=np.float32)
    outputs = session.run(None, {input_meta.name: input_tensor})
    return {"output": outputs[0].tolist()}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

**Key points:**
- Pre-built ONNX Runtime wheels for Jetson are on the [Jetson Zoo](https://elinux.org/Jetson_Zoo) — do not build from source
- Engine caching avoids multi-minute TRT builds on restart
- Always list providers in order: TensorRT → CUDA → CPU
- Set `trt_max_workspace_size` to 1GB on 4GB devices, 2GB on 8GB

### Option C: Direct TensorRT Engine Serving

For maximum performance, skip ONNX Runtime and use TensorRT's Python API directly:

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# Load pre-built .engine file
runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
with open("model.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()
```

**Trade-off:** Fastest inference but more complex code, no automatic fallback for unsupported ops.

### Option D: jetson-containers NanoLLM (Best for Full Voice Pipeline)

If you want the complete listen-think-speak loop with an LLM:

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.agents.voice_chat \
    --model /data/models/llama-3-8b-instruct \
    --asr=whisper \
    --tts=piper
```

This handles the entire pipeline in one optimized container with Whisper (TRT), Piper, and a quantized LLM.

---

## 5. Development Workflow

### Cross-Compilation from x86 to ARM64

**Option 1: Docker Buildx + QEMU (Simplest)**

```bash
# One-time setup on x86 host
docker run --rm --privileged multiarch/qemu-user-static --reset -p yes
docker buildx create --name jetson-builder --driver docker-container --use
docker buildx inspect --bootstrap

# Build and push ARM64 image
docker buildx build --platform linux/arm64 \
  -t your-registry/voice-assistant:latest \
  --push .
```

**Option 2: NVIDIA Cross-Compilation Container (Fastest builds)**

Use `nvcr.io/nvidia/jetpack-linux-aarch64-crosscompile-x86:6.x` — provides native x86 cross-compiler toolchain, no QEMU emulation overhead.

**Option 3: Build on Jetson (Simplest, slowest)**

```bash
# On the Jetson itself
docker build -t voice-assistant:latest .
```

Viable for Python-only projects. For C++/CUDA, expect 5-10x longer build times vs. x86 cross-compilation.

### Multi-Stage Dockerfile for Voice Assistant

```dockerfile
# Stage 1: Build (on x86 via QEMU or on Jetson)
FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-jetpack:r36.4.0 AS builder

RUN apt-get update && apt-get install -y \
    python3-pip python3-dev cmake build-essential \
    libsndfile1-dev portaudio19-dev

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Stage 2: Runtime (slim)
FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-cuda:12.6-runtime

# Copy only what's needed
COPY --from=builder /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=builder /usr/local/bin /usr/local/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 libsndfile1 portaudio19-dev curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
COPY --from=builder /app/trt_cache /app/trt_cache

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
  CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["python3", "server.py"]
```

### Remote Development with VS Code

```json
// .vscode/settings.json — Remote SSH to Jetson
{
  "remote.SSH.remotePlatform": {
    "jetson-orin": "linux"
  }
}
```

Workflow:
1. **VS Code Remote-SSH** to Jetson for editing/debugging
2. **Dev Containers** extension with `--runtime nvidia` in devcontainer.json
3. Build containers on x86, push to registry, pull on Jetson for production

### Testing Locally Before Deploying

```bash
# On x86 host: test application logic (no GPU)
docker build --platform linux/arm64 -t voice-assistant:test .
docker run --platform linux/arm64 voice-assistant:test python3 -m pytest tests/

# On Jetson: test with GPU
docker run --runtime nvidia -it voice-assistant:latest python3 -c "
import onnxruntime as ort
print('Available providers:', ort.get_available_providers())
assert 'TensorrtExecutionProvider' in ort.get_available_providers()
print('GPU access verified')
"
```

---

## 6. Monitoring and Management

### jtop for Resource Monitoring

```bash
# Install on host
sudo pip3 install -U jetson-stats

# Run in container (mount the socket)
docker run --rm -it \
  -v /run/jtop.sock:/run/jtop.sock \
  your-container
```

**Important limitation:** `jtop` provides **system-wide** metrics only — no per-container GPU breakdown.

| Tool | Per-Container CPU/RAM | Per-Container GPU | System GPU/Power/Temp |
|------|:----:|:----:|:----:|
| `jtop` | No | No | Yes (best UI) |
| `docker stats` | Yes | No | No |
| `tegrastats` | No | No | Yes (CLI) |
| `nvidia-smi` | N/A | N/A | Not supported on Jetson |

**Recommended combo:** Run `jtop` on host for thermals/power + `docker stats` for per-container CPU/RAM.

### Logging Strategy

```yaml
# In docker-compose.yml
services:
  voice-assistant:
    logging:
      driver: "json-file"
      options:
        max-size: "50m"
        max-file: "5"
```

For production, ship logs to a remote collector (Loki, CloudWatch) since NVMe storage on Jetson is limited.

### Health Checks

```python
# In your FastAPI server
@app.get("/health")
async def health():
    """Health check endpoint for Docker and systemd"""
    try:
        # Verify GPU is accessible
        dummy = np.zeros((1, 1), dtype=np.float32)
        session.run(None, {input_meta.name: dummy})
        return {"status": "healthy", "gpu": True}
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": str(e)}
        )
```

### Remote Management

```bash
# SSH with port forwarding for jtop web UI
ssh -L 8888:localhost:8888 user@jetson-ip

# Quick status check script
ssh user@jetson-ip "docker ps && echo '---' && sudo tegrastats --interval 1000 | head -5"
```

For fleet management, consider:
- **Tailscale** for zero-config VPN access
- **Balena** for OTA container updates across multiple Jetsons
- **Prometheus + Grafana** with a `jetson-stats` exporter for dashboards

---

## 7. Voice Assistant: Specific Architecture Recommendation

### Recommended Stack

```
┌─────────────────────────────────────────────┐
│          Single Docker Container            │
│                                             │
│  ┌─────────────┐  ┌──────────────────────┐  │
│  │ openwakeword │──│  Audio Capture       │  │
│  │ (~100 MB)   │  │  (PyAudio/sounddevice)│  │
│  └──────┬──────┘  └──────────────────────┘  │
│         │ wake word detected                │
│  ┌──────▼──────┐                            │
│  │ Whisper TRT │  (faster-whisper or        │
│  │ (~1 GB)     │   whisper_trt)             │
│  └──────┬──────┘                            │
│         │ transcript                        │
│  ┌──────▼──────┐                            │
│  │ App Logic   │  (Intent routing,          │
│  │ (~100 MB)   │   API calls, LLM optional) │
│  └──────┬──────┘                            │
│         │ response text                     │
│  ┌──────▼──────┐                            │
│  │ Piper TTS   │  (fast, low memory)        │
│  │ (~300 MB)   │                            │
│  └─────────────┘                            │
│                                             │
│  FastAPI server on :8000 (control/status)   │
└─────────────────────────────────────────────┘
         │
    NVMe SSD: models, TRT engine cache, logs
```

### Memory Budget

| Component | Estimated RAM |
|-----------|:------------:|
| OS + JetPack (headless) | 1.5 GB |
| Docker overhead | 0.3 GB |
| openwakeword | 0.1 GB |
| Whisper small.en (TRT FP16) | 1.0 GB |
| Piper TTS | 0.3 GB |
| Application + Python runtime | 0.4 GB |
| Audio buffers | 0.2 GB |
| **Total used** | **~3.8 GB** |
| **Remaining for LLM or headroom** | **~4.2 GB** |

### Key Configuration Decisions

| Decision | Recommendation | Rationale |
|----------|---------------|-----------|
| Container count | 1 | Save ~500MB overhead on 8GB |
| Network mode | `host` | Sub-ms audio latency |
| Base image | `l4t-jetpack:r36.4.0` | Full SDK for TRT builds |
| Build location | x86 cross-compile, test on Jetson | Fast builds, accurate tests |
| Model format | TensorRT FP16 engines | 2-5x faster than ONNX |
| Serving framework | FastAPI + ONNX Runtime TRT EP | Light overhead, easy debugging |
| Power mode | MAXN (`nvpmodel -m 0`) | Maximum inference speed |
| Storage | NVMe SSD mandatory | SD cards are too slow for model loading |
| Auto-start | systemd + Docker Compose | Survives reboots, clean shutdown |
| Monitoring | jtop (host) + `/health` endpoint | Thermals + app health |
| Wake word | openwakeword (Wyoming) | Low resource, good accuracy |
| ASR | faster-whisper or whisper_trt | TRT optimization critical |
| TTS | Piper | Fast, low memory, good quality |

### Startup Sequence

1. systemd starts Docker Compose
2. `nvpmodel -m 0` + `jetson_clocks` (in ExecStartPre)
3. Container starts, loads TRT engine cache from NVMe
4. Warm-up inference (30-120s first boot, <5s with cache)
5. Health check passes, service is ready
6. openwakeword listens on microphone

### What NOT to Do

- Do not run a desktop GUI — wastes 500MB
- Do not use `--gpus all` — use `--runtime nvidia`
- Do not run Triton for a single-user voice assistant — overhead not justified
- Do not use SD card for Docker storage — NVMe is mandatory
- Do not skip TensorRT conversion — raw ONNX is 2-5x slower
- Do not use multiple containers for the voice pipeline on 8GB
- Do not set `trt_max_workspace_size` above 2GB on 8GB devices
- Do not forget to enable swap (4-8GB on NVMe) as a safety net

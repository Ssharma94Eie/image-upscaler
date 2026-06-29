# Architecture overview

## At a glance

```
                ┌─────────────────────────────────────────────────┐
                │              MacBook (Apple Silicon)             │
                │                                                  │
                │   ┌─────────────────────────────────────────┐    │
   POST /upscale│   │  FastAPI: app/main.py                    │    │
   ──────────▶  │   │  • 3-tier backend selector              │    │
                │   │  • priority: remote → coreml → onnx      │    │
                │   └──────────┬──────────────────────────────┘    │
                │              │                                   │
                │              │ if remote set & reachable         │
                │              ▼                                   │
                │   ┌─────────────────────────────────────────┐    │
                │   │  app/remote_backend.py  (httpx)         │    │
                │   └──────────┬──────────────────────────────┘    │
                │              │ HTTP POST (multipart image)       │
                └──────────────┼───────────────────────────────────┘
                               │
                  ┌────────────▼─────────────┐
                  │   WireGuard / LAN        │
                  └────────────┬─────────────┘
                               │
                ┌──────────────▼───────────────────────────────────┐
                │   GPU VM (RTX 3070, CUDA 12.1.1, TensorRT 8.6)   │
                │                                                   │
                │   ┌─────────────────────────────────────────┐    │
                │   │  worker/server.py  (FastAPI :9000)      │    │
                │   │  • download ONNX if missing             │    │
                │   │  • warm up TensorRT engine (cached)     │    │
                │   │  • split image → tiles → infer → stitch │    │
                │   │  • ORT_TENSORRT_FP16_ENABLE=1            │    │
                │   └─────────────────────────────────────────┘    │
                │                                                   │
                │   /tmp/trt_cache (named vol) — engine persists    │
                │   /app/models      (named vol) — ONNX persists    │
                └───────────────────────────────────────────────────┘
```

## Two runtimes, one code path

| Side | What runs | How |
|---|---|---|
| Mac | Apple Silicon native | CoreML (ANE/GPU) via `coremltools.mlpackage` |
| Mac | Cross-platform fallback | ONNX Runtime via `onnxruntime` (CPU EP) |
| VM | NVIDIA GPU | ONNX Runtime GPU + TensorRT execution provider |

The same `/upscale` HTTP API works on both — the caller doesn't care which
backend actually ran the inference.

## Where state lives

| State | Lives in | Survives container restart? |
|---|---|---|
| ONNX model | `models/swinir-realsr-x4.onnx` (named vol on VM) | yes (named volume) |
| CoreML package | `models/realesrgan-x4plus.mlpackage` (Mac filesystem) | yes (gitignored dir) |
| TRT engine cache | `/tmp/trt_cache` (named vol on VM) | yes (named volume) |
| Logs | container stdout | no (use `docker compose logs`) |
| Settings | env vars + pydantic-settings | n/a (declarative) |

## Network surface

| From | To | Protocol | Auth |
|---|---|---|---|
| Client | Mac `:8000` | HTTP | none (assumes trusted LAN) |
| Mac | VM `:9000` | HTTP (multipart) | none (assumes VPN/LAN) |
| VM | `huggingface.co`, `github.com` | HTTPS | none (model downloads at startup) |

## Process model

- Both services are **stateless**. No DB. No file storage beyond models.
- Either side can be restarted independently without losing data.
- The worker is a single replica — no shared state, no leader election.
  Horizontal scaling would require a queue (out of scope for now).

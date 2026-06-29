# Status

> **Last updated:** 2026-06-30
> **Owner:** shubham

---

## TL;DR

A 4× image upscaler that runs **natively on Apple Silicon (CoreML/ANE)** and
dispatches to a **remote GPU worker on an NVIDIA VM (SwinIR-L via TensorRT
FP16)** when reachable. Mac sends the whole image over HTTP; the worker tiles
it, runs the model, stitches it back, returns PNG.

Dev workflow: `git pull && make -C worker update` on the VM picks up code
changes via bind-mount — no rebuild needed for `*.py` edits.

---

## What's working

| Feature | Status | Where |
|---|---|---|
| Apple-Silicon native inference (CoreML) | ✅ working | `app/main.py` → `coreml_engine` |
| 3-tier backend selector (remote → coreml → onnx) | ✅ working | `app/main.py` |
| Remote GPU worker (TensorRT FP16) | ✅ working | `worker/server.py` |
| Mac → worker HTTP dispatch | ✅ working | `app/remote_backend.py` |
| Worker model download (SwinIR-L ONNX, sha256) | ✅ working | `worker/server.py::_download_if_needed` |
| Worker dev compose with bind-mount | ✅ working | `worker/docker-compose.yml` |
| Worker production compose (baked image) | ✅ working | `worker/docker-compose.yml` `worker-build` |
| Persistent TRT engine cache across restarts | ✅ working | named vol `trt_cache` |
| `make update` (git pull + restart) workflow | ✅ working | `worker/Makefile` |
| Stub-worker end-to-end smoke test | ✅ verified | see `sessions/2026-06-29-…` |

## What's NOT built / next

- [ ] End-to-end test on real RTX 3070 VM (compose validated, but no VM yet)
- [ ] CI: lint + type-check + smoke test on PR
- [ ] Image-format auto-detect on `/upscale` (currently always PNG)
- [ ] Optional web UI (out of scope for now — CLI + HTTP only)
- [ ] Top-level `Makefile` that orchestrates Mac + worker Makefiles
- [ ] Combined `docker-compose.yml` at repo root that includes the worker

---

## Stack (as of 2026-06-30)

| Layer | Tech | Pinned at |
|---|---|---|
| Mac service | FastAPI 0.115.0 + uvicorn 0.30.6 | `requirements.txt` |
| Mac inference | `onnxruntime` 1.19.2 OR native `coremltools` 9.0 | `requirements*.txt` |
| Worker service | FastAPI 0.115.0 + uvicorn 0.30.6 | `worker/requirements.txt` |
| Worker inference | `onnxruntime-gpu` 1.19.2 → TensorRT 8.6 FP16 | `worker/requirements.txt` |
| Worker base image | `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` | `worker/Dockerfile` |
| Python | 3.11 | everywhere |
| Models | SwinIR-L RealSR (default) + Real-ESRGAN x4plus (alt) | `models/` (gitignored) |

---

## Run commands

### Mac (Apple Silicon)

```bash
cd /Users/shubham/Desktop/work/apps/image-upscaler
source .venv/bin/activate
python scripts/download_model.py            # first time only
uvicorn app.main:app --reload --port 8000
```

### GPU VM (worker)

```bash
cd ~/image-upscaler/worker

# First time
make up                                     # builds + starts worker-dev
make logs                                   # cold start: 2-3 min TRT engine build
make status                                 # container + /health

# Day-to-day
make update                                 # git pull --ff-only && restart && tail logs
make restart                                # just restart, no git pull

# When deps or Dockerfile change
make rebuild

# One-off GPU check
make gpu                                    # runs nvidia-smi -L
```

### Verify Mac is using the worker

```bash
UPSCALER_REMOTE_WORKER_URL=http://gpu-vm.local:9000 \
  uvicorn app.main:app --port 8000

curl -s http://localhost:8000/health | jq
# Expect: "active_providers": ["RemoteUpscaler"]
```

---

## Blockers

_None right now._

---

## Repo layout (high level)

```
image-upscaler/
├── app/                       # Mac-side FastAPI service
│   ├── main.py                # backend selector, /upscale, /health
│   ├── remote_backend.py      # HTTP client to GPU worker
│   ├── inference.py           # ONNX Runtime provider auto-detect
│   ├── coreml_engine.py       # native CoreML upscaler
│   ├── image_utils.py         # tiling / padding / reassembly
│   ├── config.py              # pydantic settings
│   └── schemas.py             # Pydantic models
├── worker/                    # GPU VM worker
│   ├── server.py              # FastAPI GPU inference service
│   ├── Dockerfile             # CUDA 12.1.1 + cuDNN 8 + Python 3.11
│   ├── requirements.txt
│   ├── docker-compose.yml     # dev + build + tools profiles
│   ├── Makefile               # up/restart/update/logs/rebuild
│   ├── download_model.py      # CLI: pre-download ONNX models
│   └── README.md
├── scripts/                   # model downloader (Mac-side)
├── models/                    # ONNX + .mlpackage (gitignored)
├── tests/                     # smoke tests
├── docs/                      # ← you are here
├── Dockerfile                 # Mac-side service image (VARIANT=cuda|cpu)
├── docker-compose.yml         # Mac-side compose (cuda + cpu)
└── README.md
```

---

## Recent sessions

- 2026-06-29 — Remote GPU worker: built `worker/server.py`, `Dockerfile`, `docker-compose.yml`, `Makefile`. Verified end-to-end with stub worker. — [`sessions/2026-06-29-remote-gpu-worker.md`](sessions/2026-06-29-remote-gpu-worker.md)

# 2026-06-29 — Remote GPU worker

## Goal

Wire up the RTX 3070 VM as a remote inference backend. The Mac should
forward `/upscale` to the worker when reachable, and fall back to CoreML
when not. The whole thing should be dev-friendly: change a file on the VM
→ `git pull` → restart → picked up.

## What we built

### Mac side

| File | What it does |
|---|---|
| `app/remote_backend.py` | httpx-based client to the worker. `RemoteBackend` class with `is_reachable()`, `upscale()`, `name`. |
| `app/main.py` | Added 3-tier backend selector. New module-level vars: `_remote_backend`, `_native_coreml`, `_using_native_coreml`, `_backend_kind`. |
| `app/config.py` | Added `remote_worker_url: str = ""` and `remote_timeout: float = 600.0`. |

### Worker side

| File | What it does |
|---|---|
| `worker/server.py` | FastAPI service. `Upscaler` class, `_download_if_needed`, `_resolve_config`, `/health`, `/upscale`. CLI entry point. |
| `worker/Dockerfile` | CUDA 12.1.1 + cuDNN 8 + Python 3.11. `ARG REQS_HASH=dev` for cache invalidation. |
| `worker/requirements.txt` | `onnxruntime-gpu==1.19.2`, FastAPI 0.115, uvicorn 0.30.6, Pillow 10.4, NumPy 1.26.4, pydantic 2.9.2, pydantic-settings 2.5.2, httpx 0.27.2. |
| `worker/docker-compose.yml` | Dev + build + tools profiles. Named vols `trt_cache` + `onnx_models`. Bind-mounts `server.py`, `download_model.py`, `requirements.txt`, `../app/`. |
| `worker/Makefile` | `up / restart / update / logs / status / shell / gpu / rebuild / clean / pull / down`. |
| `worker/download_model.py` | CLI wrapper for pre-downloading models inside the container. |
| `worker/README.md` | Deploy + dev workflow docs. |

## Tradeoffs visible at the time

- **Bind mount vs volume for source code.** Chose bind mount (`.` on the
  host → `/app` in container) so a `git pull` followed by `docker compose
  restart` picks up code changes without rebuilding the image. Cost: the
  container's filesystem can read your host, so be careful what you mount.
- **`runtime: nvidia` vs `deploy.resources.reservations.devices`.** Set
  both. Older Docker Engine (pre-25) needs `runtime: nvidia`; newer
  ignores it when the device reservation is present. Both works everywhere.
- **TRT engine cache as a named volume.** Decided to NOT mount a host
  directory for `trt_cache` because the engine is GPU-specific and
  useless across hosts. A named volume keeps it tied to the VM's lifetime
  but disappears on `down -v`.
- **Healthcheck `start_period: 3m0s`.** First cold start takes 2-3 min
  for the TRT engine compile. If start_period is too short, the healthcheck
  kills the container before it's even ready.

## Verification

End-to-end with a stub worker on `:9999`:

```bash
UPSCALER_REMOTE_WORKER_URL=http://127.0.0.1:9999 uvicorn app.main:app --port 8000
```

```bash
$ curl -s http://localhost:8000/health | jq
{
  "active_providers": ["RemoteUpscaler"],
  "available_providers": ["RemoteUpscaler", "CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
  "model_loaded": true,
  "scale": 4,
  "tile_size": 256
}

$ curl -X POST -F 'file=@/tmp/test_input.png' http://localhost:8000/upscale -D /tmp/h
HTTP/1.1 200 OK
content-type: image/png
x-scale: 4
x-width-in: 40
x-height-in: 30
x-width-out: 160
x-height-out: 120
x-elapsed-ms: 7.4
x-worker-providers: StubExecutionProvider
x-worker-elapsed-ms: 1.0
```

Stub output was 160×120 (4× of 40×30). ✅

Compose profile validation:

```bash
$ docker compose --profile default config   # full render OK
$ docker compose --profile build  config --quiet   # exit 0
$ docker compose --profile tools  config --quiet   # exit 0
```

## Bugs found and fixed during this session

| Bug | Fix |
|---|---|
| `multi_replace_string_in_file` overlapping operations garbled `app/main.py` | Surgically repaired each block with `replace_string_in_file` |
| Env var `UPSCALER_REMOTE_WORKER` (without `_URL`) silently ignored by pydantic-settings | Renamed everywhere → `UPSCALER_REMOTE_WORKER_URL` (pydantic-settings uses the field name verbatim with prefix) |
| TRT engine cache would be wiped on every `docker compose restart` | Moved to named volume `trt_cache` |

## Created / updated docs

- ADRs: [0003](../decisions/0003-remote-worker-arch.md), [0004](../decisions/0004-tensorrt-fp16-on-rtx-3070.md), [0005](../decisions/0005-three-tier-backend-priority.md)
- Known issues: [pydantic env-var naming](../known-issues/pydantic-env-var-naming.md), [TRT engine build time](../known-issues/tensorrt-engine-build-time.md)
- Architecture: [backend-selector.md](../architecture/backend-selector.md), [worker.md](../architecture/worker.md), [overview.md](../architecture/overview.md)
- This file

## What's still left

- End-to-end test on the real RTX 3070 VM
- Top-level Makefile that orchestrates Mac + worker
- Combined `docker-compose.yml` at repo root that includes the worker
- Image-format auto-detect (currently always PNG)

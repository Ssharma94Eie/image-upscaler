# Remote GPU worker

A self-contained FastAPI service that runs the upscaler on the NVIDIA VM.
Decoupled from the Mac — different image, different port, different compose.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/health` | — | JSON status, active providers |
| `POST` | `/upscale` | `multipart: file=<image>` | PNG bytes |

### `GET /health`

```json
{
  "status": "ok",
  "model": "swinir-l",
  "providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
  "scale": 4,
  "tile_size": 256,
  "model_path": "/app/models/swinir-realsr-x4.onnx"
}
```

### `POST /upscale`

```bash
curl -X POST -F 'file=@input.png' http://gpu-vm.local:9000/upscale -o out.png
```

Response headers:

| Header | Meaning |
|---|---|
| `x-scale` | Output/input scale (4) |
| `x-width-in`, `x-height-in` | Input dims (px) |
| `x-width-out`, `x-height-out` | Output dims (px) |
| `x-elapsed-ms` | Total request time (ms) |
| `x-providers` | EPs used for inference |
| `x-worker-version` | Server version string |

## Stack

| Layer | Choice |
|---|---|
| Base image | `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` |
| Python | 3.11 (built into the base) |
| Web | FastAPI 0.115.0 + uvicorn[standard] 0.30.6 |
| Inference | `onnxruntime-gpu` 1.19.2 (TRT EP → CUDA EP → CPU EP) |
| Image I/O | Pillow 10.4.0 + NumPy 1.26.4 |
| HTTP client (server-side) | n/a — receives multipart via FastAPI |
| HTTP client (Mac-side) | httpx 0.27.2 (`app/remote_backend.py`) |

## Cold-start path (first run on a fresh VM)

1. Docker pulls `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` (~700 MB)
2. `pip install` (~1 min on a fast link, ~3-5 min on slow)
3. Container starts → `worker/server.py` runs
4. `_download_if_needed` downloads SwinIR-L ONNX (~110 MB), sha256-verified
   - Cached in named vol `onnx_models` after first run
5. ONNX Runtime creates a TensorRT FP16 engine (~2-3 min)
   - Cached in named vol `trt_cache` after first run
6. Service is ready (healthcheck goes green)

Subsequent restarts: steps 1, 4, 5 are instant (cache hit). Container is
ready in < 5 s.

## Warm path (steady state)

```
client → POST /upscale (multipart) → save to PIL.Image
                                     ↓
                          split_into_tiles(256)         [app/image_utils]
                                     ↓
                          for tile in tiles:
                              ORT.run(tile)            [TensorRT EP]
                                     ↓
                          assemble_tiles + unpad
                                     ↓
                          encode PNG, return
```

## Files

| File | Purpose |
|---|---|
| `worker/server.py` | FastAPI app, `Upscaler` class, `_download_if_needed`, model registry |
| `worker/requirements.txt` | Python deps |
| `worker/Dockerfile` | CUDA base + Python + deps + code COPY |
| `worker/docker-compose.yml` | dev / build / tools profiles |
| `worker/Makefile` | `make up / restart / update / logs / status / rebuild / clean` |
| `worker/download_model.py` | CLI: pre-download models without starting the server |
| `worker/README.md` | Operator-facing deploy + dev guide |

## Why a separate service, not a library?

- **Different language runtime**: Mac uses native Apple libs; VM uses CUDA.
  Coupling them in one process would force one of the two to install things
  it doesn't use.
- **Independent scaling**: VM can be restarted without touching Mac.
- **Independent hardware**: Mac dies → VM still serving; VM dies → Mac falls
  back to CoreML.
- **Network locality**: the heavy work (image bytes) goes over the LAN once
  to the VM, not to a third party.

See [`decisions/0003-remote-worker-arch.md`](../decisions/0003-remote-worker-arch.md).

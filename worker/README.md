# Image Upscaler GPU Worker

Backend service that runs the upscaler on **NVIDIA GPUs via TensorRT** and
exposes it as a plain HTTP endpoint. Designed to run on a remote VM/bare-metal
with an RTX-class GPU and be called from the Mac-side dispatcher.

## TL;DR

```bash
# On the RTX 3070 host
docker run --gpus all --rm -p 9000:9000 \
  -v trt-cache:/tmp/trt_cache \
  image-upscaler-worker

# On the Mac
UPSCALER_REMOTE_WORKER_URL=http://gpu-vm.local:9000 \
uvicorn app.main:app --port 8000
```

The Mac-side service now automatically dispatches every `/upscale` to the GPU
worker. Check `GET /health` — `active_providers` shows `["RemoteUpscaler"]`.

---

## Hardware & OS requirements

* **NVIDIA GPU** with CUDA-12 driver (RTX 20/30/40/50 series, A100, H100, etc.)
* **Docker** ≥ 20.10 with [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
* **GPU memory** ≥ 2 GB free (SwinIR-L needs ~600 MB; TensorRT engine ~1.2 GB FP16)

For VMs: enable GPU passthrough (VFIO on Linux / Hyper-V on Windows Server /
vGPU on supported hypervisors). Verified working on KVM/QEMU with PCI passthrough.

---

## Quick start — Docker

```bash
# 1. Build (one-time, ~3 min — pulls CUDA image + Python deps)
docker build -t image-upscaler-worker -f worker/Dockerfile .

# 2. Run
docker run --gpus all --rm \
  -p 9000:9000 \
  -v trt-cache:/tmp/trt_cache \           # persist TensorRT engine cache
  -e UPSCALER_MODEL=swinir-l \            # or realesrgan-x4plus
  image-upscaler-worker
```

On first start:
1. Downloads the ONNX model (~110 MB for SwinIR-L)
2. Builds a TensorRT engine for the model's input shape — **~2-3 minutes** for SwinIR-L (64×64); subsequent runs reuse the cache.
3. Starts uvicorn on port 9000.

Check it's up:

```bash
curl http://localhost:9000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "active_providers": ["TensorrtExecutionProvider", "CPUExecutionProvider"],
  "scale": 4,
  "model_variant": "swinir-l"
}
```

---

## Quick start — bare Python

```bash
# On the GPU host (Python 3.11, NVIDIA driver + CUDA-12)
pip install -r worker/requirements.txt

python worker/server.py --host 0.0.0.0 --port 9000
```

The Dockerfile does the same thing minus the container wrapping. Choose this
path if you can't run Docker on the VM.

---

## Dev workflow with docker compose

The **recommended** way to run the worker on a VM is the bundled
`worker/docker-compose.yml`. It bind-mounts the source so code changes take
effect on a restart — no rebuild needed for `.py` edits:

```bash
cd worker                    # from the repo on the VM
docker compose up -d worker-dev
docker compose logs -f worker-dev

# Edit code, then:
git pull && docker compose restart worker-dev
```

A `Makefile` in `worker/` wraps the common commands:

| Target | Effect |
|---|---|
| `make up` | Start the dev worker (bind-mounted, persists TRT cache) |
| `make restart` | Restart after a code change |
| `make update` | `git pull` + restart in one shot |
| `make logs` | Follow logs |
| `make shell` | Open a shell in the container |
| `make status` | Container status + `/health` JSON |
| `make gpu` | `nvidia-smi` from inside the container (uses the `tools` profile) |
| `make rebuild` | Force image rebuild — only needed when `worker/requirements.txt` changes |
| `make clean` | Stop + delete volumes (TRT engine, ONNX models) |

### Why bind-mount for dev?

* **`git pull && docker compose restart worker-dev`** picks up any
  `app/*.py` or `worker/*.py` change — no rebuild, no image push.
* TensorRT engine cache and ONNX models live in named volumes (`trt_cache`,
  `onnx_models`), so they survive restarts. First-start takes ~3 min
  (TensorRT engine build for SwinIR-L); subsequent restarts are seconds.
* Bind mounts are `:ro` (read-only) so a misbehaving container can't corrupt
  your working tree.

### When does it rebuild?

Only when one of these changes:

* `worker/requirements.txt` (cached via `REQS_HASH` build arg)
* `worker/Dockerfile` itself
* You change base image with `docker compose pull && make rebuild`

For `.py` / `.env` changes, just `make restart`.

### Production-style baked image

When you're ready to ship a self-contained image (no bind mounts, deps baked
in), use the `build` profile:

```bash
docker compose --profile build up -d worker-build
```

This uses the same `worker/Dockerfile` but doesn't mount your working tree
— the model, deps, and code all live inside the image.

---

## Configuration

All knobs come from environment variables:

| Env var | Default | Purpose |
|---|---|---|
| `UPSCALER_MODEL` | `swinir-l` | `swinir-l` or `realesrgan-x4plus` |
| `UPSCALER_MODEL_URL` | per-variant | Custom ONNX URL override |
| `UPSCALER_MODEL_SHA256` | per-variant | Optional integrity check |
| `UPSCALER_MODEL_PATH` | `models/swinir-realsr-x4.onnx` | Where to cache the model |
| `UPSCALER_TILE_SIZE` | `64` (SwinIR) / `256` (ESRGAN) | Inference tile size |
| `UPSCALER_TILE_PAD` | `4` (SwinIR) / `8` (ESRGAN) | Tile overlap (input pixels) |
| `UPSCALER_PROVIDERS` | `["TensorrtExecutionProvider","CUDAExecutionProvider","CPUExecutionProvider"]` | ORT priority |
| `UPSCALER_TRT_CACHE` | `/tmp/trt_cache` | TensorRT engine cache dir |
| `UPSCALER_MAX_IMAGE_PIXELS` | `50000000` | Reject larger inputs |
| `PORT` | `9000` | HTTP listen port |

### Switching models

```bash
# SwinIR-L (quality, default)
docker run --gpus all -p 9000:9000 \
  -e UPSCALER_MODEL=swinir-l image-upscaler-worker

# Real-ESRGAN-x4plus (faster, lower quality)
docker run --gpus all -p 9000:9000 \
  -e UPSCALER_MODEL=realesrgan-x4plus image-upscaler-worker

# Custom private model
docker run --gpus all -p 9000:9000 \
  -e UPSCALER_MODEL_URL=https://my-host/my-model.onnx \
  -e UPSCALER_MODEL_SHA256=... \
  -e UPSCALER_TILE_SIZE=128 \
  image-upscaler-worker
```

---

## API

### `POST /upscale`

Multipart upload of one image; returns the upscaled PNG bytes.

```bash
curl -X POST http://gpu-vm:9000/upscale \
     -F "file=@sample.jpg" \
     -o upscaled.png \
     -D - | grep -i '^x-'

# X-Scale: 4
# X-Width-In: 800
# X-Height-In: 600
# X-Width-Out: 3200
# X-Height-Out: 2400
# X-Elapsed-Ms: 4521.3
# X-Workers-Providers: TensorrtExecutionProvider,CPUExecutionProvider
```

### `GET /health`

Returns backend info. Use this from a load balancer or to verify GPU
acceleration is actually configured (`TensorrtExecutionProvider` must appear).

---

## Performance

On a single RTX 3070 (8 GB VRAM, CUDA 12.1, TensorRT 8.6 FP16):

| Model | 800×600 → 3200×2400 | GPU utilisation |
|---|---|---|
| SwinIR-L via TensorRT | ~6-9 s | 70-85 % |
| Real-ESRGAN-x4plus via TensorRT | ~1.5-2.5 s | 80-90 % |

(CPU baselines: SwinIR-L ~7 min, Real-ESRGAN ~30 s.)

The bottleneck is tile count (165 tiles for 800×600 with SwinIR's 64×64 tile);
each tile is sub-millisecond on GPU but dispatch / data movement adds ~30 ms.
For larger images a tile-fusion kernel optimisation in TensorRT would cut
this further.

---

## Security

This service has **no authentication or encryption** — protect it at the
network layer. Common set-ups:

1. **WireGuard/Tailscale**: put the GPU VM and Mac on a private mesh network
   and use the wg IP for `UPSCALER_REMOTE_WORKER_URL`.
2. **SSH tunnel** (simplest):
   ```bash
   # On the Mac
   ssh -L 9000:localhost:9000 gpu-vm-user@gpu-vm.host
   UPSCALER_REMOTE_WORKER_URL=http://localhost:9000 uvicorn app.main:app
   ```
3. **Reverse proxy**: front it with nginx + TLS + basic-auth in production.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `TensorrtExecutionProvider not in available providers` | Install `onnxruntime-gpu==1.19.2`, not the CPU build |
| First request takes minutes | TensorRT engine compilation — wait. Subsequent requests reuse `/tmp/trt_cache`. |
| `CUDA out of memory` | Reduce batch (this service is batch=1) or pick a smaller model |
| Inference slower than CPU | Make sure `--gpus all` is actually being applied; check `nvidia-smi` during inference |
| `libcudart.so not found` | CUDA driver mismatch. Pin `onnxruntime-gpu` to a version matching your driver: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html |

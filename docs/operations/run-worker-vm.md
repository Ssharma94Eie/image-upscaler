# Run on the GPU VM

## Prerequisites

- Linux VM with NVIDIA driver installed
- `nvidia-container-toolkit` installed and configured
  ([instructions](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html))
- Docker Engine ≥ 20.10 with Compose v2
- Repo cloned: `git clone <repo-url> ~/image-upscaler`
- Port 9000 open on the VM (or WireGuard tunnel to it)

Verify GPU is visible from Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base nvidia-smi
```

## First-time deploy

```bash
cd ~/image-upscaler/worker

make up
# Equivalent to: docker compose up -d worker-dev

make logs
# Tail logs. First run downloads SwinIR-L ONNX (~110 MB) and compiles
# the TRT FP16 engine (~2-3 min). Subsequent restarts are seconds.
```

The first `make up` builds the image. ~3 GB total pull. Takes 5-10 min on
a fast link.

## Health check

```bash
make status
# Shows container status + curl /health JSON
```

Or manually:

```bash
curl -s http://localhost:9000/health | jq
```

```json
{
  "status": "ok",
  "model": "swinir-l",
  "providers": [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
  ],
  "scale": 4,
  "tile_size": 256
}
```

## Test from the Mac

```bash
UPSCALER_REMOTE_WORKER_URL=http://gpu-vm.local:9000 \
  uvicorn app.main:app --port 8000

curl -s http://localhost:8000/health | jq .active_providers
# Expect: ["RemoteUpscaler"]

curl -X POST -F 'file=@/tmp/test.png' http://localhost:8000/upscale -o /tmp/out.png
```

## Update the model

```bash
UPSCALER_MODEL=realesrgan-x4plus make restart
```

Or set it permanently in the env (then `make up`/`make restart` will pick it up).

## Production image (no bind mounts)

The `worker-build` profile bakes the source code into the image — no
host filesystem is needed at runtime. Use this for shipping to a remote
machine, or as the "stable" service that runs alongside `worker-dev`:

```bash
docker compose --profile build up -d worker-build
# Builds the image (~3 min if no cache, seconds if cached) and starts it
```

## Cleanup

```bash
make clean    # docker compose down -v — REMOVES the TRT engine cache and ONNX model
make down     # docker compose down      — keeps volumes
```

`make clean` is destructive: next `make up` will re-download the model and
re-compile the engine.

# TensorRT engine build time (cold start)

## Problem

First run of the worker takes **2-3 minutes** to become healthy. Subsequent
runs are seconds.

## Cause

`onnxruntime-gpu` with the TensorRT execution provider compiles the ONNX
graph into a TensorRT engine on first inference. For SwinIR-L (~110 MB
ONNX with ~30 GB of attention matrices), this is a non-trivial compile.

## How to verify

```bash
docker logs -f image-upscaler-worker-dev
# Look for:
#   "Building TensorRT engine..."
#   "TensorRT engine built in 2m47s"
#   "TRT cache: HIT" or "TRT cache: MISS"
```

The engine is written to `ORT_TENSORRT_CACHE_PATH` (default
`/tmp/trt_cache` — we mount this as a named volume so it persists).

## Healthcheck must wait

The default Compose healthcheck has `start_period` in seconds. If you set
it too low, the healthcheck will mark the container unhealthy before the
engine is built, and Docker may restart it in a loop.

We set:

```yaml
healthcheck:
  start_period: 3m0s     # 3 minutes
  interval: 30s
  retries: 3
```

If your model is larger or your VM is slower, bump `start_period`.

## When does the cache get blown?

- Different GPU (engine is GPU-specific)
- Different CUDA version
- Different TensorRT version
- Different ONNX Runtime version
- `make clean` (which runs `docker compose down -v`)

## What to do if cold start keeps killing the container

1. Check `docker inspect image-upscaler-worker-dev | jq '.[0].State.Health.Status'`
2. If `unhealthy`, the healthcheck is failing too early
3. Bump `start_period` in `worker/docker-compose.yml`
4. Or pre-warm the engine with `make up && make logs` and let it finish
   before relying on healthcheck

## Related

- [Architecture: worker](../architecture/worker.md)
- [ADR 0004: TensorRT FP16 on RTX 3070](../decisions/0004-tensorrt-fp16-on-rtx-3070.md)

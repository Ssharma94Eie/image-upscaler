# Backend selector

The Mac service (`app/main.py`) auto-picks one of three backends at startup.

## Priority order

```
1. Remote GPU worker     (if UPSCALER_REMOTE_WORKER_URL set & reachable)
   ↓ fallback if unreachable
2. Native CoreML         (if models/*.mlpackage exists)
   ↓ fallback if missing
3. ONNX Runtime          (always — uses whatever EPs are available)
```

## Decision logic

```python
remote_url = settings.remote_worker_url   # UPSCALER_REMOTE_WORKER_URL
coreml_pkg = Path("models/realesrgan-x4plus.mlpackage")

if remote_url and probe_worker(remote_url, timeout=3.0):
    backend = RemoteBackend(remote_url)   # → "RemoteUpscaler"
elif coreml_pkg.exists():
    backend = NativeCoreMLUpscaler()      # → "CoreMLExecutionProvider"
else:
    backend = OnnxUpscaler()              # → "CPUExecutionProvider" (or CUDA on Linux)
```

The check is **at startup**. If the worker goes down mid-session, the Mac
service continues to run (the next `/upscale` call will fail with a clear
`httpx.ConnectError`).

## How each is reported

`GET /health` returns:

```json
{
  "status": "ok",
  "model_loaded": true,
  "active_providers": ["RemoteUpscaler"],
  "available_providers": ["RemoteUpscaler", "CoreMLExecutionProvider", "CPUExecutionProvider"],
  "tile_size": 256,
  "scale": 4
}
```

- `active_providers` — the one currently in use (1 element)
- `available_providers` — all three, in priority order
- `tile_size` / `scale` — model-dependent

## Tuning knobs

| Env var | Default | Effect |
|---|---|---|
| `UPSCALER_REMOTE_WORKER_URL` | `""` (disabled) | If non-empty, prefer worker |
| `UPSCALER_REMOTE_TIMEOUT` | `600.0` | Worker call timeout (s) |
| `UPSCALER_TILE_SIZE` | `256` | Tile edge (px). Smaller = less VRAM, more seams. |
| `UPSCALER_LOG_LEVEL` | `INFO` | DEBUG/INFO/WARNING |

## Why this order

1. **Worker is fastest** on a real 4× upscale (RTX 3070 + TensorRT FP16 ≫
   anything Apple Silicon can do at 256-tile SwinIR-L). Put it first.
2. **CoreML is fastest local** (ANE offload) — preferred over CPU ONNX.
3. **ONNX Runtime is the always-works safety net.** If both the worker is
   unreachable and no CoreML package, fall back to ONNX CPU.

See [`decisions/0005-three-tier-backend-priority.md`](../decisions/0005-three-tier-backend-priority.md)
for the why-not-otherwise reasoning.

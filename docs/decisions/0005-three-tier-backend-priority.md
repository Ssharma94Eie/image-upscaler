# 0005 — 3-tier backend priority (remote → coreml → onnx)

**Status:** accepted
**Date:** 2026-06-29
**Supersedes:** —
**Superseded by:** —

## Context

The Mac service can run inference in 3 different ways. We need a deterministic
rule for which to pick at startup.

| Backend | When available | Quality | Speed on Mac | Use case |
|---|---|---|---|---|
| Remote worker | VM up & reachable | Best (SwinIR-L) | Network-bound | Default on dev box |
| Native CoreML | `.mlpackage` exists | Very good (ESRGAN) | ANE/GPU, fast | Mac-only fallback |
| ONNX Runtime | Always (CPU EP) | Good (depends on model) | Slowest | Last-resort safety net |

## Decision

**Priority order: remote → coreml → onnx.** Selected once at startup, with
a short HTTP probe to the worker. If the probe fails, drop down to the next
tier with a clear log message.

```python
# app/main.py — startup
if settings.remote_worker_url and probe_worker(url, timeout=3.0):
    backend = RemoteBackend(url)         # → "RemoteUpscaler"
elif Path("models/realesrgan-x4plus.mlpackage").exists():
    backend = NativeCoreMLUpscaler()     # → "CoreMLExecutionProvider"
else:
    backend = OnnxUpscaler()             # → "CPUExecutionProvider"
```

## Consequences

- ✅ Zero-config: works on any Mac (CoreML fallback), any VM (worker), any
  Linux box (ONNX)
- ✅ Best quality when worker is up
- ✅ Graceful degradation if worker is down
- ✅ Single `GET /health` call surfaces which backend is active
- ❌ The decision is **at startup, not per-request**. If the worker goes down
  mid-session, `/upscale` calls fail with a 502 until the Mac service is
  restarted.
- ❌ The probe is a `GET /health` which loads the model in the worker the
  first time. First probe on a cold worker = 2-3 min wait, but the Mac
  service has a 3 s timeout and falls back. So no harm done.

## Alternatives considered

- **Per-request selection** — would let us survive a worker flap, but adds
  latency to every call (probe before every request) and complicates
  retries. Not worth it.
- **ONNX → CoreML → remote** (reverse order) — would be Mac-first, but
  defeats the purpose of having a GPU VM at all.
- **No fallback, hard-fail** — simpler, but one transient outage kills the
  user experience.

## Tuning

- `UPSCALER_REMOTE_WORKER_URL` — empty disables the worker
- `UPSCALER_REMOTE_TIMEOUT` — probe timeout (3 s default; long enough to
  cover a TCP handshake to LAN/VPN, short enough to not annoy the user
  when the worker is down)
- `UPSCALER_LOG_LEVEL=DEBUG` — see which tier was picked and why

# 0004 — TensorRT FP16 on consumer RTX 3070

**Status:** accepted
**Date:** 2026-06-29
**Supersedes:** —
**Superseded by:** —

## Context

The worker runs `onnxruntime-gpu` on the VM. Two main EP choices:

- **CUDAExecutionProvider** — direct cuDNN/cuBLAS, FP32 by default
- **TensorrtExecutionProvider** — compiles the ONNX into a TensorRT engine,
  supports FP32, FP16, INT8

## Decision

Use the **TensorRT execution provider with FP16 precision**.

```python
providers = [
    ("TensorrtExecutionProvider", {
        "trt_fp16_enable": True,
        "trt_engine_cache_path": "/tmp/trt_cache",
    }),
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
```

## Consequences

- ✅ ~2× speedup over FP32 CUDA on the 3070 (which has 17 TFLOPS FP16 vs
  8.6 TFLOPS FP32)
- ✅ Engine cache (`/tmp/trt_cache`) means the ~3 min compile only happens
  once per model + GPU + CUDA version
- ✅ No measurable quality loss for the upscaler task (we're not training)
- ❌ Cold start: 2-3 min for the engine compile (worker healthcheck
  `start_period: 3m0s` to handle this)
- ❌ Engine is GPU-specific — moving to a different card forces a rebuild
- ❌ FP16 overflow is theoretically possible; not observed in practice for
  the SwinIR-L / ESRGAN architectures

## Alternatives considered

- **CUDA EP, FP32** — simpler, no compile step, but ~2× slower
- **CUDA EP, FP16** — possible but ONNX Runtime's CUDA FP16 is less
  optimized than TensorRT FP16
- **INT8** — would be ~3× faster than FP32 but requires calibration data
  (we don't have a labeled dataset). Overkill for 4× super-resolution.

## Implementation notes

- Engine cache is in a **named Docker volume** (`trt_cache`) so `docker
  compose restart` doesn't trigger a rebuild
- `ORT_TENSORRT_FP16_ENABLE=1` env var controls precision
- `ORT_TENSORRT_CACHE_PATH=/tmp/trt_cache` controls cache location
- See `known-issues/tensorrt-engine-build-time.md` for the cold-start UX

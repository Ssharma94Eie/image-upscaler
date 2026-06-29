# 0001 — ONNX Runtime over PyTorch direct

**Status:** accepted
**Date:** 2026-06-28
**Supersedes:** —
**Superseded by:** —

## Context

We need cross-platform inference of a 4× super-resolution model. PyTorch
is the obvious choice for prototyping but pulls in ~2 GB of CUDA + a Python
training-oriented stack. ONNX Runtime is a smaller, inference-only runtime
with multiple execution providers (CPU, CUDA, TensorRT, CoreML, DirectML).

## Decision

Use **ONNX Runtime** as the runtime, with the model's weights exported to
`.onnx` once. Pick the execution provider at startup from what's installed.

## Consequences

- ✅ Smaller runtime, faster cold start, no training stack
- ✅ Single ONNX file deploys to CPU, GPU, ANE, NPU — same bytes
- ✅ TensorRT EP on NVIDIA → near-CUDA performance with engine caching
- ✅ Apple Silicon can fall back to CPU EP; CoreML conversion is an extra
  step (see 0005) but is also possible
- ❌ Some PyTorch ops don't export cleanly → must sometimes simplify the
  model before export (no dynamic control flow, no data-dependent shapes)
- ❌ Debugging is harder (no `pdb` into the model graph)

## Alternatives considered

- **PyTorch direct** — too heavy; would have to install CUDA on the Mac
  (impossible) or accept CPU-only everywhere
- **TensorFlow / TFLite** — adds a second ML stack; TFLite is fine on phones
  but ugly on server
- **OpenVINO** — Intel-only, doesn't fit Apple Silicon or RTX consumer cards
- **Raw cuDNN / Metal kernels** — too low-level for a side project

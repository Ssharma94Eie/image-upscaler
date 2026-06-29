# 0002 — SwinIR-L as default worker model

**Status:** accepted
**Date:** 2026-06-28
**Supersedes:** —
**Superseded by:** —

## Context

The worker is running on an RTX 3070 — a real consumer GPU with 8 GB VRAM
and ~17 TFLOPS FP16. We have a choice of upscaler architectures:

- **SwinIR-L (RealSR)** — windowed-attention transformer, ~110 MB ONNX,
  visibly sharper on natural photos
- **Real-ESRGAN x4+** — conv-stack GAN, ~64 MB ONNX, faster, "good enough"
- **BSRGAN / StableSR** — newer, larger, often overkill

## Decision

Default the worker to **SwinIR-L (RealSR)**. Keep Real-ESRGAN x4+ as a
configurable alternative (`UPSCALER_MODEL=realesrgan-x4plus`).

## Consequences

- ✅ Visibly better output quality on natural photos (people, landscapes)
- ✅ RTX 3070 has enough VRAM and compute to handle it
- ✅ Pairs well with TensorRT FP16 (see 0004)
- ❌ Larger model file (110 MB download) and longer engine compile (~3 min)
- ❌ Smaller internal tile (64×64) means more seams if we don't overlap
  properly (we do, see `architecture/tiles.md`)
- ❌ Slower than Real-ESRGAN (~2-3× per megapixel)

## Alternatives considered

- **Real-ESRGAN x4+** as default — would be ~2× faster but visibly softer on
  fine textures (foliage, hair). Acceptable for casual use; not for archival.
- **BSRGAN** — more robust to degradations but larger (~140 MB) and the
  RealSR variant is sharper on clean inputs.
- **StableSR** — diffusion-based, requires more than 8 GB VRAM.

## Related

- Mac-side default is **Real-ESRGAN x4+** (CoreML) — different constraints.
  See `architecture/models.md`.

# Models

What models we support, where the weights come from, and how they're picked.

## Supported models

| Key | Model | Weights (ONNX) | Default tile | Notes |
|---|---|---|---|---|
| `swinir-l` | SwinIR-Large (RealSR) | `swinir-realsr-x4.onnx` (~110 MB) | 256 | Default on the worker |
| `realesrgan-x4plus` | Real-ESRGAN x4+ | `realesrgan-x4plus.onnx` (~64 MB) | 256 | Mac-side default, CoreML |
| `realesrgan-x4plus-anime` | Real-ESRGAN x4+ (anime-finetuned) | `realesrgan-x4plus-anime.onnx` | 256 | Anime/cartoon content |
| `swinir-l-anime` | SwinIR-Large (anime-finetuned) | `swinir-anime-x4.onnx` | 256 | Anime content, sharper |

## How to add a new model

1. Find a pre-trained ONNX (or convert a PyTorch model: `torch → onnx` via
   `torch.onnx.export`, or `torch → onnx → coreml` via `onnx2torch` +
   `coremltools.convert`).
2. Drop the file under `models/` (Mac) or in the named vol `/app/models/` (VM).
3. Register it in `worker/server.py::_resolve_config` (worker) and
   `app/inference.py` + `app/coreml_engine.py` (Mac).
4. Document it in [`models.md`](models.md) and add an ADR.

## Where weights live

| Host | Location | Mount |
|---|---|---|
| Mac | `models/*.onnx`, `models/*.mlpackage` | filesystem (gitignored) |
| VM (worker) | `/app/models/*.onnx` | named vol `onnx_models` |
| HF (canonical) | `https://huggingface.co/...` | n/a |

Weights are **gitignored** (they're huge, 60-110 MB each). Re-download
with `python scripts/download_model.py` or `python worker/download_model.py`.

## Why SwinIR-L is the default on the worker

SwinIR-L (RealSR) is visibly sharper than Real-ESRGAN on natural photos —
the windowed-attention transformer captures global context that ESRGAN's
conv stack misses. It's also larger and slower, which is fine on an RTX 3070
but painful on Apple Silicon (because of the 64-tile constraint). Hence:

- **Worker** = SwinIR-L (default), high quality
- **Mac native (CoreML)** = Real-ESRGAN x4+ (faster on ANE, 256-tile, plenty
  good for most photos)

See [`decisions/0002-swinir-l-as-default.md`](../decisions/0002-swinir-l-as-default.md).

## TensorRT engine caching

`onnxruntime-gpu` with the TensorRT execution provider compiles the ONNX
into an FP16 engine on first inference. The engine is written to
`ORT_TENSORRT_CACHE_PATH` (default `/tmp/trt_cache`) and reused on subsequent
runs.

- **Cold**: ~2-3 min compile time
- **Warm**: <1 s lookup

We mount this as the named vol `trt_cache` in the worker compose so the engine
survives `docker compose down` (but is wiped by `make clean` / `down -v`).

## Why FP16

The RTX 3070 has 8.6 TFLOPS FP32 and 17.4 TFLOPS FP16. For inference,
FP16 is **2× faster** with **no perceptible quality loss** on a 4× upscaler
(we're not training). The activation/weight ranges fit comfortably in FP16
for the SwinIR-L / ESRGAN architectures.

Trade-off: technically FP16 overflow risk. Not observed in practice.
See [`decisions/0004-tensorrt-fp16-on-rtx-3070.md`](../decisions/0004-tensorrt-fp16-on-rtx-3070.md).

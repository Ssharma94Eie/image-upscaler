# Image Upscaler

Cross-platform 4× image upscaler powered by **SwinIR-L (large) + ONNX Runtime**.
The same code path runs on:

| Host                       | ONNX Runtime Execution Provider                  |
| -------------------------- | ------------------------------------------------ |
| NVIDIA GPU (Linux/WSL)     | `CUDAExecutionProvider` (or TensorRT)            |
| Apple Silicon (M1/M2/M3/M4)| `CPUExecutionProvider` (recommended) or CoreML   |
| Any CPU                   | `CPUExecutionProvider`                           |

The provider is auto-detected at startup from what's installed locally — no
`if running on Mac: …` branching in app code.

> **Default model: SwinIR-L** (`swinir_realsr_x4.onnx`, ~110 MB). A
> windowed-attention transformer trained for real-world 4× super-resolution.
> Visibly sharper than Real-ESRGAN on natural photos; ~6–10× slower on
> Apple Silicon because of the smaller inference tile (64×64 vs 256×256).
> See [Choosing a model](#choosing-a-model) below for the alternatives.

---

## Project layout

```
image-upscaler/
├── app/
│   ├── config.py          # Settings + provider priority list
│   ├── inference.py       # Provider auto-detect + Upscaler class
│   ├── coreml_engine.py   # Native CoreML upscaler
│   ├── remote_backend.py  # HTTP client to the GPU worker
│   ├── image_utils.py     # Tiling / padding / reassembly (fixed-shape aware)
│   ├── schemas.py         # Pydantic models
│   └── main.py            # FastAPI app: /upscale, /health + 3-tier backend
├── worker/                # GPU VM FastAPI service (TensorRT/CUDA)
│   ├── server.py          # /upscale, /health
│   ├── Dockerfile         # nvidia/cuda + Python 3.11 + onnxruntime-gpu
│   ├── docker-compose.yml # dev / build / tools profiles + bind mounts
│   ├── Makefile           # make up / restart / update / logs / status / rebuild
│   ├── download_model.py  # CLI: pre-download ONNX models
│   ├── requirements.txt
│   └── README.md
├── scripts/
│   └── download_model.py  # Mac-side model downloader
├── models/                # ONNX + .mlpackage (gitignored)
├── docs/                  # Architecture, decisions, session logs, ops
├── Dockerfile             # Mac-side service (VARIANT=cuda|cpu)
├── docker-compose.yml     # Mac-side compose (cuda + cpu)
└── requirements.txt
```

---

## Documentation

> **Looking for context?** Start at [`docs/README.md`](docs/README.md) — the
> index for everything else below.

| Want to know… | Read |
|---|---|
| Where are we right now? | [`docs/status.md`](docs/status.md) |
| What are we building? | [`docs/architecture/`](docs/architecture/README.md) |
| Why this, not that? | [`docs/decisions/`](docs/decisions/README.md) (ADRs) |
| What did we build, in order? | [`docs/sessions/`](docs/sessions/README.md) |
| How do I run/deploy/update? | [`docs/operations/`](docs/operations/README.md) |
| What's broken / risky? | [`docs/known-issues/`](docs/known-issues/README.md) |

---

## Run on macOS (Apple Silicon, primary dev host)

Docker on macOS cannot pass Metal/ANE into Linux containers, so we run the
service natively:

```bash
cd image-upscaler
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py            # ~110 MB, sha256-verified, cached after first run
uvicorn app.main:app --reload --port 8000
```

Verify the model is loaded:

```bash
curl -s http://localhost:8000/health | jq
```

Expected on an M-series Mac with the default provider priority:

```json
{
  "status": "ok",
  "model_loaded": true,
  "active_providers": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
  "available_providers": ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
  "tile_size": 64,
  "scale": 4
}
```

> **Why `CoreMLExecutionProvider` first?** On Apple Silicon, CoreML drives
> the Apple Neural Engine / GPU, which is what most users want to see being
> exercised (Activity Monitor). For **SwinIR-L** specifically CoreML only
> accelerates ~25 % of the graph; the remaining nodes run on CPU. Empirically
> (SwinIR-L 128×128 → 512×512 on M-series) the timing is close to even, with
> CoreML slightly *faster* after the first inference once the ANE program is
> compiled. For very large images the dispatch overhead can flip the result
> the other way; in that case override with
> `UPSCALER_PROVIDERS='["CPUExecutionProvider","CoreMLExecutionProvider"]'`.

---

## Run on an NVIDIA GPU host

```bash
# CPU-only sanity build (smallest image, ~1.5 GB)
docker build -t image-upscaler:cpu  --build-arg VARIANT=cpu  .

# CUDA build (requires nvidia-container-toolkit on the host)
docker build -t image-upscaler:cuda --build-arg VARIANT=cuda .

docker compose up upscaler-cuda
```

`active_providers` on an NVIDIA box should look like:

```json
["CUDAExecutionProvider", "CPUExecutionProvider"]
```

---

## Try it

```bash
# Health
curl -s http://localhost:8000/health | jq

# Upscale — output comes back as the image bytes; the headers describe it
curl -X POST http://localhost:8000/upscale \
     -F "file=@sample.jpg" \
     -o upscaled.png \
     -D - | grep -i '^x-'
# X-Scale: 4
# X-Width-In: 1920
# X-Height-In: 1080
# X-Width-Out: 7680
# X-Height-Out: 4320

# Other formats
curl -X POST 'http://localhost:8000/upscale?fmt=webp&quality=85' \
     -F "file=@sample.jpg" -o upscaled.webp
```

---

## Tuning

| Env var                       | Default                                         | Meaning                                                                                                  |
| ----------------------------- | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `UPSCALER_MODEL_PATH`         | `models/swinir-realsr-x4.onnx`                  | Path to the ONNX file                                                                                    |
| `UPSCALER_MODEL_URL`          | HF `Heliosoph/swinir-onnx`                      | Override to pin a different model                                                                         |
| `UPSCALER_MODEL_SHA256`       | pinned sha256 of the default model              | Set to `""` to disable the post-download integrity check                                                 |
| `UPSCALER_TILE_SIZE`          | `64` (SwinIR) / `256` (Real-ESRGAN)             | Side length of an inference tile. **Pinned to 64 for SwinIR** (fixed input shape). Lower → less VRAM.     |
| `UPSCALER_TILE_PAD`           | `4` (SwinIR) / `8` (Real-ESRGAN)                | Overlap (in input pixels) between tiles. Small overlap masks seam artifacts at tile boundaries.           |
| `UPSCALER_PROVIDERS`          | see `app/config.py`                             | JSON-encoded priority list, e.g. `["CUDAExecutionProvider","CPUExecutionProvider"]`                       |
| `UPSCALER_MAX_IMAGE_PIXELS`   | `50_000_000`                                    | Safety cap on input size                                                                                 |

---

## Choosing a model

The service is model-agnostic: any 4× super-resolution ONNX with NCHW float
inputs/outputs in `[0, 1]` works. The current defaults favour **quality** over
**speed**.

| Model                                          | Size   | Quality | Tile | Speed on M-series    | License      |
| ---------------------------------------------- | -----: | :-----: | ---: | -------------------: | ------------ |
| **SwinIR-L** (default) `Heliosoph/swinir-onnx` | 110 MB | ★★★★★  | 64   | ~3 s/tile (CoreML, warm) | Apache-2.0   |
| SwinIR-M  `rocca/swin-ir-onnx`                 | 61 MB  | ★★★★   | 256  | fast on CoreML       | Apache-2.0   |
| Real-ESRGAN-x4plus `SceneWorks/real-esrgan-onnx` | 64 MB  | ★★★    | 256  | very fast on CoreML  | BSD-3-Clause |

**SwinIR-L** is the quality leader but its 64×64 fixed input window means
each tile inference is small and the per-tile overhead dominates. On
Apple Silicon CoreML accelerates only ~25% of the graph; the rest still
runs on CPU. End-to-end it's roughly a wash vs pure-CPU for this model,
but CoreML keeps the Apple Neural Engine active (visible in Activity
Monitor), which is what most users expect.

**SwinIR-M** is a faster drop-in if you want transformer-quality output
without the per-tile overhead — it accepts dynamic H/W so the existing
`tile_size=256, tile_pad=8` defaults apply directly.

**Real-ESRGAN-x4plus** is the fastest and the previous default; kept as a
fallback option in this README for low-end hardware.

### Switching models

```bash
# SwinIR-M (drop-in, dynamic shape)
UPSCALER_MODEL_URL='https://huggingface.co/rocca/swin-ir-onnx/resolve/main/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.onnx' \
UPSCALER_MODEL_PATH=models/swinir-m.onnx \
UPSCALER_TILE_SIZE=256 UPSCALER_TILE_PAD=8 \
python scripts/download_model.py

# Real-ESRGAN-x4plus (fastest)
UPSCALER_MODEL_URL='https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx' \
UPSCALER_MODEL_PATH=models/realesrgan-x4plus.onnx \
UPSCALER_TILE_SIZE=256 UPSCALER_TILE_PAD=8 \
python scripts/download_model.py
```

You can also pre-place any `.onnx` at `models/swinir-realsr-x4.onnx` (or
wherever `UPSCALER_MODEL_PATH` points) and the download step is skipped.

---

## Performance notes

Per-tile latency on an Apple M-series (M1/M2/M3/M4) for a 64×64 SwinIR-L tile:

| Provider                                     | Per-tile | Notes                                                                 |
| -------------------------------------------- | -------: | --------------------------------------------------------------------- |
| `CoreMLExecutionProvider` (+ CPU fallback)   | ~3 s     | ANE/GPU used; ~25 % of graph accelerated (4676 nodes, 1176 supported) |
| `CPUExecutionProvider`                       | ~2.6 s   | No cross-device dispatch overhead                                     |

For Real-ESRGAN the ranking flips (CoreML is much faster) — the provider
ranking in `app/config.py` is intentionally generic, so use `UPSCALER_PROVIDERS`
to tune for your specific model.

If you're upscaling very large images (say 4 MP+), benchmark both
priorities — dispatch overhead accumulates with tile count and pure CPU can
catch up or overtake.

---

## Why ONNX Runtime (and not PyTorch / ncnn / Core ML native)?

* **One model, two runtimes.** Export your SR model to ONNX once; ship the
  same file everywhere.
* **EP auto-detect.** `onnxruntime` reports which providers your local
  build supports. We pick the best one available from a priority list and
  always keep CPU as the fallback.
* **Tiny image.** The `onnxruntime` wheel is ~12 MB vs ~2 GB for PyTorch.
* **Production-proven.** This is exactly how Immich's `immich-machine-learning`
  service works (which your other repo, [`../immich-ml`](../immich-ml), already
  uses via its `-armnn` image).
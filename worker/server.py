"""GPU worker service — runs SwinIR-L (or Real-ESRGAN) on TensorRT/CUDA.

Deployed on a host with an NVIDIA GPU (laptop, VM, bare-metal). Exposes a
simple HTTP API: POST /upscale with a multipart image, returns the upscaled
image bytes. Designed to be called by the Mac-side dispatcher
(`app/remote_backend.py`) but works standalone too — curl it directly.

Why this exists:
    ONNX Runtime's CoreML EP only accelerates ~25% of SwinIR-L's graph on
    Apple Silicon, so we proxy to a real NVIDIA box where TensorRT can
    accelerate the entire graph. Expected GPU utilisation: 70-90% on RTX
    series, matching LM Studio territory.

Usage (on the GPU host):
    pip install -r requirements.txt
    python server.py --host 0.0.0.0 --port 9000

    # Or via Docker (recommended):
    docker build -t image-upscaler-worker -f Dockerfile .
    docker run --gpus all --rm -p 9000:9000 image-upscaler-worker

The service auto-downloads and compiles the model on first start. On RTX
boxes TensorRT build for SwinIR-L (64x64) takes ~20s; the engine is then
cached in /tmp/trt_cache for subsequent runs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

# Worker uses the same tiling utilities as the Mac service. We add /app to the
# path so `app.image_utils` resolves when this file lives at /app/server.py
# inside the container (matches the Dockerfile's COPY layout).
import sys
sys.path.insert(0, "/app")

from app.image_utils import (  # noqa: E402
    assemble_tiles,
    pad_to_tile_multiple,
    split_into_tiles,
    unpad_image,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("gpu-worker")


# --- Model registry ----------------------------------------------------------

# Each entry: (default URL, default sha256, default tile_size, default tile_pad)
# Override via UPSCALER_MODEL_URL / UPSCALER_MODEL_SHA256 / UPSCALER_TILE_SIZE
# / UPSCALER_TILE_PAD at runtime.
MODELS: dict[str, dict] = {
    "swinir-l": {
        "url": "https://huggingface.co/Heliosoph/swinir-onnx/resolve/main/swinir_realsr_x4.onnx",
        "sha256": "16b23beb2daf21b51aaa74caf6a3e2d6a5c6c6e991bd5e3e1f1dc7a3f6a49e7f",
        "tile_size": 64,
        "tile_pad": 4,
        "scale": 4,
        "description": "SwinIR-L (large) — quality-first windowed-attention transformer",
    },
    "realesrgan-x4plus": {
        "url": "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x4.onnx",
        "sha256": "",
        "tile_size": 256,
        "tile_pad": 8,
        "scale": 4,
        "description": "Real-ESRGAN-x4plus — fastest, lower quality",
    },
}


# --- Config ------------------------------------------------------------------


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


class WorkerConfig:
    model_variant: str = _env("UPSCALER_MODEL", "swinir-l")
    model_path: Path = Path(_env("UPSCALER_MODEL_PATH", "models/swinir-realsr-x4.onnx"))
    model_url: str = _env("UPSCALER_MODEL_URL", "")
    model_sha256: str = _env("UPSCALER_MODEL_SHA256", "")
    tile_size: int = int(_env("UPSCALER_TILE_SIZE", "0"))
    tile_pad: int = int(_env("UPSCALER_TILE_PAD", "0"))
    trt_cache_dir: str = _env("UPSCALER_TRT_CACHE", "/tmp/trt_cache")
    max_image_pixels: int = int(_env("UPSCALER_MAX_IMAGE_PIXELS", "50000000"))
    providers_json: str = _env(
        "UPSCALER_PROVIDERS",
        '["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]',
    )


def _resolve_config() -> tuple[Path, str, str, int, int, int]:
    """Fill in defaults from the variant registry if env vars are unset."""
    cfg = WorkerConfig()
    spec = MODELS.get(cfg.model_variant, MODELS["swinir-l"])
    if not cfg.model_url:
        cfg.model_url = spec["url"]
    if not cfg.model_sha256 and spec.get("sha256"):
        cfg.model_sha256 = spec["sha256"]
    if cfg.tile_size <= 0:
        cfg.tile_size = spec["tile_size"]
    if cfg.tile_pad <= 0:
        cfg.tile_pad = spec["tile_pad"]
    return (
        cfg.model_path,
        cfg.model_url,
        cfg.model_sha256,
        cfg.tile_size,
        cfg.tile_pad,
        spec["scale"],
    )


# --- Model download ----------------------------------------------------------


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _download_if_needed(target: Path, url: str, expected_sha: str) -> None:
    if target.exists() and target.stat().st_size > 0:
        if expected_sha:
            actual = _sha256_of_file(target)
            if actual.lower() != expected_sha.lower():
                log.warning("Existing %s has wrong sha256; redownloading", target)
                target.unlink()
            else:
                log.info("Model cached at %s", target)
                return
        else:
            log.info("Model cached at %s", target)
            return

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    log.info("Downloading model from %s -> %s", url, target)

    try:
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0"))
            downloaded = 0
            chunk = 1024 * 1024
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                downloaded += len(buf)
                if total:
                    pct = downloaded / total * 100
                    log.info("  %.1f%% (%d / %d bytes)", pct, downloaded, total)

        if expected_sha:
            actual = _sha256_of_file(tmp)
            if actual.lower() != expected_sha.lower():
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"sha256 mismatch: expected {expected_sha}, got {actual}")
        tmp.replace(target)
        log.info("Model ready at %s (%d MB)", target, target.stat().st_size // (1024 * 1024))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# --- Inference engine --------------------------------------------------------


class Upscaler:
    """Thread-safe ONNX Runtime upscaler with optional TensorRT cache."""

    def __init__(self) -> None:
        self._session: Optional[ort.InferenceSession] = None
        self._lock = threading.Lock()
        self._active_providers: List[str] = []
        self._scale: int = 4

    def load(self) -> None:
        with self._lock:
            if self._session is not None:
                return

            model_path, model_url, model_sha, tile_size, tile_pad, scale = _resolve_config()
            _download_if_needed(model_path, model_url, model_sha)

            os.makedirs(WorkerConfig.trt_cache_dir, exist_ok=True)
            os.environ.setdefault("ORT_TENSORRT_CACHE_PATH", WorkerConfig.trt_cache_dir)
            # Tell TRT to build engines for whatever shapes we hit at runtime.
            os.environ.setdefault("ORT_TENSORRT_FP16_ENABLE", "1")

            providers = self._parse_providers(WorkerConfig.providers_json)
            available = set(ort.get_available_providers())
            chosen = [p for p in providers if p in available]
            if "CPUExecutionProvider" not in chosen and "CPUExecutionProvider" in available:
                chosen.append("CPUExecutionProvider")

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(1, os.cpu_count() // 2)
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            log.info("Loading %s with providers=%s", model_path, chosen)
            t0 = time.perf_counter()
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=chosen,
            )
            log.info(
                "Model loaded in %.1fs. Active providers: %s",
                time.perf_counter() - t0,
                self._session.get_providers(),
            )
            self._active_providers = list(self._session.get_providers())
            self._scale = scale

    @property
    def scale(self) -> int:
        return self._scale

    @property
    def active_providers(self) -> List[str]:
        return self._active_providers

    def _parse_providers(self, json_str: str) -> List[str]:
        import json
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    def upscale(self, image: Image.Image) -> Image.Image:
        if self._session is None:
            raise RuntimeError("Model not loaded")

        if image.width * image.height > WorkerConfig.max_image_pixels:
            raise ValueError(f"Input too large: {image.width * image.height:,} pixels")

        cfg = WorkerConfig
        rgb = image.convert("RGB")
        padded, (pad_y, pad_x) = pad_to_tile_multiple(
            rgb, cfg.tile_size if cfg.tile_size > 0 else 64, cfg.tile_pad if cfg.tile_pad > 0 else 4
        )
        arr = np.asarray(padded, dtype=np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)[None]  # NCHW

        tiles = list(split_into_tiles(arr, cfg.tile_size if cfg.tile_size > 0 else 64, cfg.tile_pad if cfg.tile_pad > 0 else 4))
        in_name = self._session.get_inputs()[0].name
        out_name = self._session.get_outputs()[0].name
        t0 = time.perf_counter()

        upscaled_tiles = []
        for tile, pos in tiles:
            out = self._session.run([out_name], {in_name: tile})[0]
            upscaled_tiles.append((out, pos))

        elapsed = time.perf_counter() - t0
        log.info(
            "Inferred %d tiles (%dx%d -> %dx%d) in %.2fs (%.2f ms/tile)",
            len(tiles),
            image.width, image.height,
            image.width * self._scale, image.height * self._scale,
            elapsed, elapsed * 1000 / max(1, len(tiles)),
        )

        stitched = assemble_tiles(
            upscaled_tiles,
            padded_size=(padded.height * self._scale, padded.width * self._scale),
            tile_size=cfg.tile_size * self._scale,
            tile_pad=cfg.tile_pad * self._scale,
        )
        hwc = stitched[0].transpose(1, 2, 0)
        hwc = np.clip(hwc * 255.0, 0, 255).astype(np.uint8)
        result = Image.fromarray(hwc, mode="RGB")
        return unpad_image(result, pad_y * self._scale, pad_x * self._scale)


upscaler = Upscaler()


# --- FastAPI -----------------------------------------------------------------


app = FastAPI(
    title="Image Upscaler GPU Worker",
    description=(
        "Backend service that runs SwinIR-L / Real-ESRGAN on TensorRT/CUDA. "
        "Intended to be deployed on an NVIDIA GPU host and called by the "
        "Mac-side dispatcher."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def _warmup() -> None:
    try:
        upscaler.load()
        log.info("Worker ready: providers=%s, scale=%d", upscaler.active_providers, upscaler.scale)
    except Exception as exc:
        log.exception("Worker startup failed: %s", exc)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if upscaler._session is not None else "loading",
        "model_loaded": upscaler._session is not None,
        "active_providers": upscaler.active_providers,
        "scale": upscaler.scale,
        "model_variant": WorkerConfig.model_variant,
    }


@app.get("/")
def root() -> dict:
    return {
        "service": "image-upscaler-worker",
        "endpoints": {"POST /upscale": "image bytes -> upscaled bytes", "GET /health": "status"},
    }


@app.post("/upscale")
async def upscale(
    file: UploadFile = File(...),
) -> Response:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")

    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode: {exc}") from exc

    t0 = time.perf_counter()
    try:
        out_img = upscaler.upscale(img)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Inference failure")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    resp = Response(content=buf.getvalue(), media_type="image/png")
    resp.headers["X-Scale"] = str(upscaler.scale)
    resp.headers["X-Width-In"] = str(img.width)
    resp.headers["X-Height-In"] = str(img.height)
    resp.headers["X-Width-Out"] = str(out_img.width)
    resp.headers["X-Height-Out"] = str(out_img.height)
    resp.headers["X-Elapsed-Ms"] = f"{elapsed_ms:.1f}"
    resp.headers["X-Workers-Providers"] = ",".join(upscaler.active_providers)
    return resp


# --- CLI ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Image upscaler GPU worker")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "9000")))
    parser.add_argument("--workers", type=int, default=int(os.getenv("WEB_CONCURRENCY", "1")))
    args = parser.parse_args()

    import uvicorn
    uvicorn.run("server:app", host=args.host, port=args.port, workers=args.workers)


if __name__ == "__main__":
    main()

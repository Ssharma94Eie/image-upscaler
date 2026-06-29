"""Cross-platform inference layer.

Single entry point that auto-detects the best ONNX Runtime Execution Provider
available on the current host and lazily loads the model on first request.

Supports:
  * NVIDIA CUDA / TensorRT  (Linux + Windows, requires onnxruntime-gpu)
  * Apple Silicon Core ML   (macOS M-series, requires onnxruntime >= 1.16)
  * CPU fallback             (everywhere)
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.image_utils import (
    assemble_tiles,
    pad_to_tile_multiple,
    split_into_tiles,
    unpad_image,
)
from app.config import settings

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------


def _sha256_of_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def available_providers() -> List[str]:
    """Return the ONNX Runtime execution providers available *on this host*."""
    return list(ort.get_available_providers())


def choose_providers(preferred: Iterable[str]) -> List[str]:
    """Pick providers in `preferred` order, filtered to those installed locally.

    Always ends with ``CPUExecutionProvider`` so the model has a guaranteed
    fallback.
    """
    available = set(available_providers())
    chosen: List[str] = []
    for p in preferred:
        if p in available:
            chosen.append(p)
    if "CPUExecutionProvider" not in chosen and "CPUExecutionProvider" in available:
        chosen.append("CPUExecutionProvider")
    elif not chosen:
        # In the unlikely event nothing is reported, force CPU.
        chosen = ["CPUExecutionProvider"]
    return chosen


# ---------------------------------------------------------------------------
# Upscaler
# ---------------------------------------------------------------------------


class Upscaler:
    """Thread-safe lazy-loading image upscaler.

    The model is loaded once on first use and reused across requests. Each
    ONNX Runtime ``InferenceSession`` is thread-safe via its ``run()`` API when
    configured with a thread pool, which is the ORT default.
    """

    def __init__(self) -> None:
        self._session: ort.InferenceSession | None = None
        self._lock = threading.Lock()
        self._active_providers: List[str] = []

    # -- model management ---------------------------------------------------

    def _ensure_loaded(self) -> ort.InferenceSession:
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:  # double-check after acquiring lock
                return self._session

            self._maybe_download()
            providers = choose_providers(settings.providers)
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(1, os.cpu_count() // 2)
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            log.info("Loading ONNX model: %s", settings.model_path)
            log.info("Requested providers (priority): %s", settings.providers)
            log.info("Available providers on this host: %s", available_providers())
            log.info("Chosen providers: %s", providers)

            self._session = ort.InferenceSession(
                str(settings.model_path),
                sess_options=sess_opts,
                providers=providers,
            )
            self._active_providers = providers
            return self._session

    def _maybe_download(self) -> None:
        if settings.model_path.exists() and settings.model_path.stat().st_size > 0:
            return
        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Model not found locally. Downloading from %s", settings.model_url)
        import urllib.request

        # Stream to disk so we don't double-buffer a ~64 MB file in memory.
        tmp_path = settings.model_path.with_suffix(settings.model_path.suffix + ".part")
        try:
            with urllib.request.urlopen(settings.model_url) as resp, \
                    open(tmp_path, "wb") as out:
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

            # Verify integrity if a hash is configured. A mismatch means the
            # download is corrupt (or the upstream silently swapped the file) —
            # refuse to keep a bad model on disk.
            if settings.model_sha256:
                actual = _sha256_of_file(tmp_path)
                if actual.lower() != settings.model_sha256.lower():
                    tmp_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Model sha256 mismatch: expected "
                        f"{settings.model_sha256}, got {actual}. "
                        f"Download deleted; check UPSCALER_MODEL_URL."
                    )

            tmp_path.replace(settings.model_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        log.info("Model saved to %s", settings.model_path)

    # -- inference ----------------------------------------------------------

    @property
    def active_providers(self) -> List[str]:
        if self._session is None:
            return []
        return self._active_providers

    @property
    def scale(self) -> int:
        """Real-ESRGAN-x4plus is fixed 4x; derive from input/output names of the model."""
        sess = self._ensure_loaded()
        meta_in = sess.get_inputs()[0]
        meta_out = sess.get_outputs()[0]
        # The model itself declares dynamic H/W; scale shows up in the
        # exported model's `stride` if present. We hardcode 4 because
        # Real-ESRGAN-x4plus ships fixed 4x upscaling.
        return 4

    def upscale(self, image: Image.Image) -> Image.Image:
        """Upscale a PIL image by the model's native scale factor."""
        if image.width * image.height > settings.max_image_pixels:
            raise ValueError(
                f"Input image too large: {image.width * image.height:,} pixels "
                f"(limit {settings.max_image_pixels:,})"
            )

        sess = self._ensure_loaded()

        # -- prepare --
        rgb = image.convert("RGB")
        padded, (pad_y, pad_x) = pad_to_tile_multiple(
            rgb, settings.tile_size, settings.tile_pad
        )
        arr = np.asarray(padded, dtype=np.float32) / 255.0  # HWC, [0,1]
        arr = arr.transpose(2, 0, 1)[None]  # NCHW, [0,1]

        # -- split into tiles --
        tiles: List[Tuple[np.ndarray, Tuple[int, int]]] = []
        for tile, (row, col) in split_into_tiles(arr, settings.tile_size, settings.tile_pad):
            tiles.append((tile, (row, col)))

        # -- run per tile --
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        upscaled_tiles: List[Tuple[np.ndarray, Tuple[int, int]]] = []
        for tile, pos in tiles:
            out = sess.run([out_name], {in_name: tile})[0]
            upscaled_tiles.append((out, pos))

        # -- stitch --
        upscale_factor = self.scale
        stitched = assemble_tiles(
            upscaled_tiles,
            padded_size=(padded.height * upscale_factor, padded.width * upscale_factor),
            tile_size=settings.tile_size * upscale_factor,
            tile_pad=settings.tile_pad * upscale_factor,
        )
        stitched_hwc = stitched[0].transpose(1, 2, 0)  # CHW -> HWC
        stitched_hwc = np.clip(stitched_hwc * 255.0, 0, 255).astype(np.uint8)

        result = Image.fromarray(stitched_hwc, mode="RGB")
        return unpad_image(result, pad_y * upscale_factor, pad_x * upscale_factor)


# module-level singleton — FastAPI will share it across requests
upscaler = Upscaler()

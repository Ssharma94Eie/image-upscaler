"""FastAPI entry point for the cross-platform image upscaler."""
from __future__ import annotations

import io
import logging
import time
from typing import Annotated

import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

from app.config import settings
from app.inference import upscaler as onnx_upscaler
from app.coreml_engine import create_upscaler as create_coreml_upscaler
from app.remote_backend import probe_worker, RemoteBackend
from app.schemas import HealthResponse, UpscaleSummary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("image-upscaler")

# Backend selection priority (highest first):
#   1. Remote GPU worker — best quality (SwinIR-L on TensorRT)
#   2. Native CoreML    — 100% ANE/GPU on Apple Silicon (Real-ESRGAN)
#   3. ONNX Runtime     — cross-platform fallback (CUDA / CoreML EP / CPU)
#
# The chosen backend is captured in module-level vars used by /upscale below.
_remote_backend: RemoteBackend | None = None
_native_coreml = None
_using_native_coreml = False
_backend_kind = "onnx"  # one of: "remote", "native_coreml", "onnx"

if settings.remote_worker_url:
    _remote_backend = probe_worker(settings.remote_worker_url, timeout=3.0)

if _remote_backend is not None:
    _backend_kind = "remote"
    log.info("Backend: REMOTE GPU WORKER -> %s", settings.remote_worker_url)
else:
    if settings.remote_worker_url:
        log.warning(
            "UPSCALER_REMOTE_WORKER_URL=%s set but worker is unreachable. "
            "Falling back to local backend.",
            settings.remote_worker_url,
        )
    _native_coreml = create_coreml_upscaler(
        coreml_path=settings.coreml_model_path,
        fallback_to_onnx=True,
    )
    _using_native_coreml = _native_coreml is not None and _native_coreml.is_loaded
    if _using_native_coreml:
        _backend_kind = "native_coreml"
        log.info("Backend: NATIVE COREML (100%% ANE/GPU) -> %s", settings.coreml_model_path)
    else:
        log.info("Backend: ONNX Runtime (cross-platform EP autodetect)")

app = FastAPI(
    title="Image Upscaler",
    description=(
        "Cross-platform 4x image upscaler powered by Real-ESRGAN + ONNX Runtime. "
        "Auto-selects CUDA (NVIDIA), Core ML (Apple Silicon), or CPU."
    ),
    version="1.0.0",
)

# Eager-load the model on startup so the first request isn't slow.
@app.on_event("startup")
def _warmup() -> None:
    try:
        if _backend_kind == "remote":
            # The worker is already warm (its own container has done the same).
            log.info("Remote worker is already warm at %s", settings.remote_worker_url)
        elif _using_native_coreml:
            _native_coreml.load()
            log.info("Native CoreML model warmed up (100%% ANE/GPU)")
        else:
            onnx_upscaler._ensure_loaded()  # noqa: SLF001
            log.info("Model warmed up. Active providers: %s", onnx_upscaler.active_providers)
    except Exception as exc:  # pragma: no cover
        log.warning("Warmup failed: %s", exc)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if _backend_kind == "remote":
        return HealthResponse(
            model_loaded=_remote_backend.is_reachable(force_refresh=True),
            active_providers=["RemoteUpscaler"],
            available_providers=["RemoteUpscaler"] + list(ort.get_available_providers()),
            tile_size=settings.tile_size,
            scale=4,
        )
    if _using_native_coreml:
        return HealthResponse(
            model_loaded=_native_coreml.is_loaded,
            active_providers=["NativeCoreML"],  # no EP fragmentation — every node on ANE/GPU
            available_providers=list(ort.get_available_providers()) + ["NativeCoreML"],
            tile_size=settings.tile_size,
            scale=4,
        )
    return HealthResponse(
        model_loaded=onnx_upscaler._session is not None,  # noqa: SLF001
        active_providers=onnx_upscaler.active_providers or [],
        available_providers=list(ort.get_available_providers()),
        tile_size=settings.tile_size,
        scale=onnx_upscaler.scale if onnx_upscaler._session is not None else None,  # noqa: SLF001
    )


# ---------------------------------------------------------------------------
# Upscale endpoint
# ---------------------------------------------------------------------------

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "image/tiff",
}


@app.post("/upscale", response_model=UpscaleSummary)
async def upscale(
    file: Annotated[UploadFile, File(description="Image to upscale (PNG/JPEG/WebP/etc.)")],
    fmt: Annotated[str | None, "Output format: png (default), jpeg, webp"] = None,
    quality: Annotated[int | None, "JPEG/WebP quality 1-100 (default 92)"] = None,
) -> Response:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type: {file.content_type}",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")

    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}") from exc

    log.info("upscale request: %dx%d %s", img.width, img.height, img.mode)
    t0 = time.perf_counter()
    worker_meta: dict = {}
    try:
        if _backend_kind == "remote":
            out_img, worker_meta = _remote_backend.upscale(img)
        elif _using_native_coreml:
            out_img = _native_coreml.upscale(img, tile_size=settings.tile_size, tile_pad=settings.tile_pad)
        else:
            out_img = onnx_upscaler.upscale(img)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        log.exception("Inference failure")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    elapsed = (time.perf_counter() - t0) * 1000

    out_fmt = (fmt or "png").lower()
    if out_fmt not in {"png", "jpeg", "webp"}:
        raise HTTPException(status_code=400, detail=f"Unsupported output format: {out_fmt}")

    buf = io.BytesIO()
    save_kwargs: dict = {"format": "PNG" if out_fmt == "png" else out_fmt.upper()}
    if out_fmt in {"jpeg", "webp"}:
        save_kwargs["quality"] = int(quality or 92)
    if out_fmt == "png":
        save_kwargs["optimize"] = True
    if out_fmt in {"jpeg"}:
        out_img = out_img.convert("RGB")
    out_img.save(buf, **save_kwargs)
    payload = buf.getvalue()

    media_type = {
        "png": "image/png",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }[out_fmt]

    resp = Response(content=payload, media_type=media_type)
    scale = 4  # Real-ESRGAN-x4plus & SwinIR-L are both 4x
    resp.headers["X-Scale"] = str(scale)
    if _backend_kind == "remote":
        resp.headers["X-Providers"] = "RemoteUpscaler"
    elif _using_native_coreml:
        resp.headers["X-Providers"] = "NativeCoreML"
    else:
        resp.headers["X-Providers"] = ",".join(onnx_upscaler.active_providers)
    resp.headers["X-Width-In"] = str(img.width)
    resp.headers["X-Height-In"] = str(img.height)
    resp.headers["X-Width-Out"] = str(out_img.width)
    resp.headers["X-Height-Out"] = str(out_img.height)
    resp.headers["X-Elapsed-Ms"] = f"{elapsed:.1f}"
    if worker_meta.get("X-Workers-Providers"):
        resp.headers["X-Worker-Providers"] = worker_meta["X-Workers-Providers"]
    if worker_meta.get("X-Elapsed-Ms-Worker"):
        resp.headers["X-Worker-Elapsed-Ms"] = worker_meta["X-Elapsed-Ms-Worker"]
    return resp

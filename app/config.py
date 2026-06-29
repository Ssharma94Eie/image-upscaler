"""Application configuration.

All runtime knobs live here so the rest of the code stays free of magic numbers
and so the same code path works on NVIDIA (CUDA), Apple Silicon (Core ML / CPU),
and bare-metal CPUs.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


# --- Cross-platform inference constants --------------------------------------

# Defaults tuned for **Real-ESRGAN-x4plus** (dynamic H/W, 256-tile), which is
# the fastest path on all platforms and the only model with a native CoreML
# (.mlpackage) backend giving 80-90 % GPU utilisation on Apple Silicon.
# SwinIR-L (64-tile, quality-first) can be activated via env vars — see README.
DEFAULT_TILE_SIZE = 256
TILE_PAD = 8  # 8-px input overlap → 32-px output overlap, averaged in assembly

# Both models normalise to [0, 1] float32, RGB NCHW.
MODEL_INPUT_SHAPE = (1, 3, -1, -1)  # NCHW, dynamic H/W


# --- ONNX Runtime Execution Provider priority --------------------------------

# ONNX Runtime picks the first available provider in this list. Order matters.
# When the native CoreML backend (.mlpackage) is available it bypasses this
# list entirely — every node compiles to ANE/GPU. This fallback list is used
# when native CoreML isn't present (e.g. NVIDIA boxes, SwinIR-L on Mac).
#
#   TensorRT   — fastest on NVIDIA when present
#   CUDA       — fallback NVIDIA
#   CoreML     — Apple Silicon GPU/ANE (partial graph, ~25-70 % of nodes)
#   CPU        — works everywhere; always available as a safety net.
#
# Override via UPSCALER_PROVIDERS (JSON-encoded list).
DEFAULT_PROVIDER_ORDER: List[str] = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
]


# --- Settings ----------------------------------------------------------------


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="UPSCALER_",
        env_file=".env",
        # `model_*` fields trip Pydantic v2's "model_" protected namespace;
        # disabling it lets us keep the public env vars documented in README.
        protected_namespaces=(),
        extra="ignore",
    )

    # -- Model paths ----------------------------------------------------------

    # ONNX model (used as fallback when native CoreML isn't available, or on
    # NVIDIA/CPU hosts). Default: Real-ESRGAN-x4plus (BSD-3-Clause, 64 MB).
    model_path: Path = Path("models/realesrgan-x4plus.onnx")

    # Native CoreML model (100 % ANE/GPU, no ONNX bridge). When this file
    # exists the service uses it directly — 38-95× faster than ONNX Runtime's
    # CoreML EP. Currently works for Real-ESRGAN (pure CNN); SwinIR's window-
    # partition attention doesn't convert cleanly via coremltools yet.
    coreml_model_path: Path = Path("models/realesrgan-x4plus.mlpackage")

    # -- Auto-download URLs ---------------------------------------------------

    # Real-ESRGAN-x4plus ONNX (BSD-3-Clause, 64 MB). Dynamic H/W, 256-tile
    # default. Fastest model on all platforms.
    model_url: str = (
        "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/"
        "real_esrgan_x4.onnx"
    )
    # To switch to SwinIR-L (Apache-2.0, 110 MB, 64-tile, higher quality):
    #   UPSCALER_MODEL_URL='https://huggingface.co/Heliosoph/swinir-onnx/resolve/main/swinir_realsr_x4.onnx'
    #   UPSCALER_MODEL_PATH=models/swinir-realsr-x4.onnx
    #   UPSCALER_TILE_SIZE=64
    #   UPSCALER_TILE_PAD=4
    #   UPSCALER_MODEL_SHA256='16b23beb2daf21b51aaa74caf6a3e2d6a5c6c6e991bd5e3e1f1dc7a3f6a49e7f'

    # Optional integrity check on freshly-downloaded models.
    # Set UPSCALER_MODEL_SHA256="" to disable.
    model_sha256: str = ""

    tile_size: int = DEFAULT_TILE_SIZE
    tile_pad: int = TILE_PAD

    providers: List[str] = DEFAULT_PROVIDER_ORDER

    max_image_pixels: int = 50_000_000  # safety: refuse > ~50 MP inputs
    output_dir: Path = Path("outputs")

    # -- Remote GPU worker ----------------------------------------------------
    # When set to a reachable URL, the Mac becomes a thin proxy to a remote
    # GPU host running SwinIR-L (or whatever model the worker is configured
    # for). See worker/README.md for deployment instructions.
    #
    # Example:
    #   UPSCALER_REMOTE_WORKER_URL=http://gpu-vm.local:9000
    #   UPSCALER_REMOTE_TIMEOUT=600
    remote_worker_url: str = ""
    remote_timeout: float = 600.0  # seconds; large images + slow GPU can take minutes


settings = Settings()

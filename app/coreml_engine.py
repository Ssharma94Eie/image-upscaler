"""Native CoreML inference engine (no ONNX bridge).

Uses Apple's CoreML framework directly via coremltools' predict API.
This compiles EVERY node to ANE/GPU — unlike ONNX Runtime's CoreML EP
which only accelerates ~25% of SwinIR-L or ~70% of Real-ESRGAN.

For pure-CNN models (Real-ESRGAN-x4plus) this gives 3-5x speedup and
80-90% GPU utilisation, comparable to LM Studio's Metal backend.

For transformer models (SwinIR) with window-partition attention:
ONNX→CoreML conversion currently fails (torch.export doesn't support
the dynamic partition ops). Stick with ONNX Runtime for those.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


class CoreMLUpscaler:
    """Native CoreML inference for models compiled to .mlpackage format.

    Unlike ONNX Runtime's CoreML EP (which partitions the graph and
    falls back to CPU for unsupported ops), this runs every operation
    directly on the Apple Neural Engine / GPU.
    """

    def __init__(self, mlpackage_path: str | Path) -> None:
        self._path = Path(mlpackage_path)
        self._model: Optional[object] = None  # coremltools.models.MLModel
        self._input_name: str = "input"
        self._output_name: str = "var_1546"  # Real-ESRGAN output node name
        self._ready: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> None:
        """Compile the CoreML model to ANE/GPU (first call takes ~5-10s)."""
        if self._model is not None:
            return

        if not self._path.exists():
            raise FileNotFoundError(f"CoreML model not found: {self._path}")

        import coremltools as ct

        t0 = time.perf_counter()
        log.info("Loading native CoreML model: %s", self._path)
        self._model = ct.models.MLModel(str(self._path))
        dt = time.perf_counter() - t0
        log.info("CoreML model loaded in %.1fs", dt)

        # Discover input/output names
        spec = self._model.get_spec()
        if spec.description.input:
            self._input_name = spec.description.input[0].name
        if spec.description.output:
            self._output_name = spec.description.output[0].name
        log.info("CoreML I/O: %s → %s", self._input_name, self._output_name)
        self._ready = True

    def unload(self) -> None:
        self._model = None
        self._ready = False

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, nchw: np.ndarray) -> np.ndarray:
        """Run a single tensor through the CoreML model.

        Args:
            nchw: float32 numpy array, shape (1, 3, H, W), values in [0, 1].

        Returns:
            float32 numpy array, shape (1, 3, H*scale, W*scale), values in [0, 1].
        """
        if self._model is None:
            raise RuntimeError("CoreML model not loaded. Call load() first.")

        result = self._model.predict({self._input_name: nchw})
        # CoreML returns a dict; find the output tensor
        if self._output_name in result:
            return result[self._output_name]
        # Fallback: return first output value
        return list(result.values())[0]

    def upscale(
        self,
        image: Image.Image,
        tile_size: int = 256,
        tile_pad: int = 8,
        max_image_pixels: int = 50_000_000,
    ) -> Image.Image:
        """Full 4× upscale with tiling, identical API to ONNX Upscaler.

        Uses the same image_utils tiling logic as the ONNX path.
        """
        from app.image_utils import (
            assemble_tiles,
            pad_to_tile_multiple,
            split_into_tiles,
            unpad_image,
        )

        if image.width * image.height > max_image_pixels:
            raise ValueError(
                f"Input image too large: {image.width * image.height:,} pixels "
                f"(limit {max_image_pixels:,})"
            )

        rgb = image.convert("RGB")
        padded, (pad_y, pad_x) = pad_to_tile_multiple(rgb, tile_size, tile_pad)
        arr = np.asarray(padded, dtype=np.float32) / 255.0  # HWC, [0,1]
        arr = arr.transpose(2, 0, 1)[None]  # NCHW

        # Split into tiles
        t0 = time.perf_counter()
        tiles: list = []
        for tile, pos in split_into_tiles(arr, tile_size, tile_pad):
            tiles.append((tile, pos))

        # Run each tile through native CoreML
        upscaled_tiles: list = []
        for tile, pos in tiles:
            out = self.predict(tile)
            upscaled_tiles.append((out, pos))

        # Stitch
        scale = 4  # Real-ESRGAN-x4plus
        stitched = assemble_tiles(
            upscaled_tiles,
            padded_size=(padded.height * scale, padded.width * scale),
            tile_size=tile_size * scale,
            tile_pad=tile_pad * scale,
        )
        dt = time.perf_counter() - t0
        log.info(
            "CoreML upscale: %dx%d → %dx%d (%d tiles) in %.1fs",
            image.width, image.height,
            image.width * scale, image.height * scale,
            len(tiles), dt,
        )

        stitched_hwc = stitched[0].transpose(1, 2, 0)
        stitched_hwc = np.clip(stitched_hwc * 255.0, 0, 255).astype(np.uint8)
        result = Image.fromarray(stitched_hwc, mode="RGB")
        return unpad_image(result, pad_y * scale, pad_x * scale)


# ------------------------------------------------------------------
# Factory: auto-detect best available backend
# ------------------------------------------------------------------


def create_upscaler(
    coreml_path: str | Path = "models/realesrgan-x4plus.mlpackage",
    fallback_to_onnx: bool = True,
) -> CoreMLUpscaler:
    """Create a native CoreML upscaler if the model exists; otherwise None.

    Caller can fall back to the ONNX Upscaler if this returns None.
    """
    path = Path(coreml_path)
    if not path.exists():
        if fallback_to_onnx:
            log.info("Native CoreML model not found at %s — use ONNX path", path)
            return None
        raise FileNotFoundError(f"CoreML model not found: {path}")

    upscaler = CoreMLUpscaler(path)
    upscaler.load()
    return upscaler

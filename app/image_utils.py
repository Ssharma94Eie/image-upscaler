"""Image tiling, padding, and reassembly helpers.

Real-ESRGAN is memory-hungry: a single 4x pass on a 4K image produces a ~16 MP
output tensor, which won't fit on consumer GPUs. We split the input into
overlapping tiles, run inference per tile, and stitch the results back with
the overlapping edge pixels averaged out to hide seams.
"""
from __future__ import annotations

from typing import Iterator, List, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------


def pad_to_tile_multiple(
    image: Image.Image, tile_size: int, tile_pad: int
) -> Tuple[Image.Image, Tuple[int, int]]:
    """Pad the bottom/right of `image` so its dims are multiples of tile_size.

    Returns the padded image and the (pad_h, pad_w) we added.
    """
    w, h = image.size
    step = tile_size - 2 * tile_pad
    if step <= 0:
        raise ValueError("tile_pad must be smaller than tile_size / 2")

    new_w = ((w + step - 1) // step) * step + 2 * tile_pad
    new_h = ((h + step - 1) // step) * step + 2 * tile_pad

    pad_w = new_w - w
    pad_h = new_h - h

    arr = np.asarray(image, dtype=np.uint8)
    padded = np.pad(
        arr,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="edge",  # reflect-like: repeats edge pixels (avoids dark seams)
    )
    return Image.fromarray(padded, mode=image.mode), (pad_h, pad_w)


def unpad_image(image: Image.Image, pad_h: int, pad_w: int) -> Image.Image:
    """Inverse of :func:`pad_to_tile_multiple` (for already-upscaled outputs)."""
    if pad_h == 0 and pad_w == 0:
        return image
    w, h = image.size
    return image.crop((0, 0, w - pad_w, h - pad_h))


# ---------------------------------------------------------------------------
# Tile splitting
# ---------------------------------------------------------------------------


def split_into_tiles(
    nchw: np.ndarray, tile_size: int, tile_pad: int
) -> Iterator[Tuple[np.ndarray, Tuple[int, int]]]:
    """Yield ``(tile, (row, col))`` for a ``(1, C, H, W)`` float tensor.

    Each yielded tile is exactly ``tile_size x tile_size`` (with edge-replication
    applied implicitly by :func:`pad_to_tile_multiple`). This guarantees
    compatibility with models that require a *fixed* input shape — e.g. SwinIR-L,
    whose windowed-attention blocks reject anything other than 64×64.

    Coordinates are in *tile-stride* units (one ``step`` per cell).
    """
    if nchw.ndim != 4 or nchw.shape[0] != 1:
        raise ValueError(f"expected (1, C, H, W); got {nchw.shape}")

    _, _, H, W = nchw.shape
    step = tile_size - 2 * tile_pad
    if step <= 0:
        raise ValueError("tile_pad must be smaller than tile_size / 2")

    # After pad_to_tile_multiple, H - 2*tile_pad is a multiple of `step`,
    # and the image's bottom/right `2*tile_pad` rows/cols are edge-replicated
    # padding. We tile exactly `rows` rows / `cols` cols of full-size tiles;
    # the last tile's edge coincides with H/W so no partial tile is needed.
    rows = (H - 2 * tile_pad) // step
    cols = (W - 2 * tile_pad) // step

    for ri in range(rows):
        for ci in range(cols):
            y0 = ri * step
            x0 = ci * step
            y1 = y0 + tile_size
            x1 = x0 + tile_size
            tile = nchw[:, :, y0:y1, x0:x1].copy()
            yield tile, (ri, ci)


# ---------------------------------------------------------------------------
# Tile assembly
# ---------------------------------------------------------------------------


def assemble_tiles(
    tiles: List[Tuple[np.ndarray, Tuple[int, int]]],
    padded_size: Tuple[int, int],
    tile_size: int,
    tile_pad: int,
) -> np.ndarray:
    """Stitch upscaled tiles into a single ``(1, C, H, W)`` tensor.

    Overlap regions are averaged to soften seams.
    """
    if not tiles:
        raise ValueError("no tiles to assemble")

    H_out, W_out = padded_size
    sample_tile = tiles[0][0]
    C = sample_tile.shape[1]
    canvas = np.zeros((1, C, H_out, W_out), dtype=np.float32)
    weight = np.zeros((1, 1, H_out, W_out), dtype=np.float32)

    for tile, (ri, ci) in tiles:
        _, _, th, tw = tile.shape
        step = tile_size - 2 * tile_pad

        y0 = ri * step
        x0 = ci * step
        y1 = y0 + th
        x1 = x0 + tw

        canvas[:, :, y0:y1, x0:x1] += tile
        weight[:, :, y0:y1, x0:x1] += 1.0

    canvas /= np.maximum(weight, 1e-6)
    return canvas

# Tiling & reassembly

The model has a **fixed input size** (e.g. 64×64 for SwinIR-L, 256×256 for
Real-ESRGAN). Real images are 1000-5000 px. We slice → infer → stitch.

## Pipeline

```
input image (any size)
   ↓
pad_to_tile_multiple(scale=4, tile=256)
   ↓
split_into_tiles(tile=256, overlap=8)
   ↓
[ (tile, x, y) for each tile ]
   ↓
infer each tile through the model (4× upscale each)
   ↓
assemble_tiles(upscaled_tiles, original_size, scale=4)
   ↓
unpad_image(pad_amounts)
   ↓
output image (4× the input)
```

## Why overlap

Convolution on tile boundaries introduces a seam. A 4-8 px overlap on each
edge gets convolved twice and we average the result. Avoids visible tiles in
the output for almost zero cost.

## Why pad to multiple

Both SwinIR-L and ESRGAN have fixed internal strides (e.g. 4×4 pixel-shuffle).
An input of, say, 250 px with a 4× stride model will not downscale back
cleanly. We pad to the next multiple of `scale * tile` (or the model's
internal stride) and unpad at the end.

## Where the code lives

- `app/image_utils.py` — `split_into_tiles`, `assemble_tiles`, `pad_to_tile_multiple`, `unpad_image`
- Re-used by **both** the Mac service and the GPU worker (worker bind-mounts
  `../app` from the repo).

## Visual

```
  Original (300×200)             Padded (304×208, 4-px pad)
  ┌────────────────────┐         ┌────────────────────┐
  │                    │         │                    │
  │                    │   →     │  ┌────┐  ┌────┐    │
  │                    │         │  │    │  │    │    │
  └────────────────────┘         │  └────┘  └────┘    │
                                │                    │
                                └────────────────────┘

  Infer each tile independently (4× upscale each)
  → each tile becomes 1024×1024

  Assemble (4× the padded size = 1216×832)
  Unpad by 16×12 px  → final 1200×800 (= 4× of 300×200)
```

## Gotcha: which "fixed size"?

The model's **internal fixed size** is not always `tile`. For SwinIR-L it's
64×64 — that's the window size of the attention. For ESRGAN it's 256×256.

We set `UPSCALER_TILE_SIZE=256` because the *input* to the model can be any
size (the model will internally pad to its stride), but **memory** scales
with the input tile. 256×256 input is the largest we can fit comfortably on
the Mac with CoreML. The 64×64 SwinIR window is handled inside the model.

If you change this, you may OOM the GPU on the VM or get a
`ResourceExhaustedError` from CoreML on the Mac.

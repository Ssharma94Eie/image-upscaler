# Architecture

The "what are we building" docs. Diagrams, components, data flow.

## Files

| Doc | What's in it |
|---|---|
| [`overview.md`](overview.md) | Bird's-eye view: where things run, how they talk |
| [`backend-selector.md`](backend-selector.md) | 3-tier backend priority: remote worker → native CoreML → ONNX |
| [`worker.md`](worker.md) | Remote GPU worker (SwinIR-L on RTX 3070 via TensorRT) |
| [`models.md`](models.md) | Supported models, where weights live, how they're picked |
| [`tiles.md`](tiles.md) | Tiling / padding / reassembly algorithm |

## Non-goals

- We do **not** ship a web UI. HTTP API + curl/CLI is the interface.
- We do **not** ship model weights. They're downloaded at runtime, sha256-verified.
- We do **not** support training or fine-tuning. Inference only.
- We do **not** support video. Single images only.
- We do **not** support batch API (yet). One image per `/upscale` call.

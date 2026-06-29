# Known issues & gotchas

Bugs and sharp edges we've hit, with workarounds. Update this when you find
a new one.

## Files

| Doc | Issue |
|---|---|
| [`pydantic-env-var-naming.md`](pydantic-env-var-naming.md) | pydantic-settings env var names |
| [`coremltools-torch-version.md`](coremltools-torch-version.md) | coremltools 9.0 vs torch 2.12 warning |
| [`tensorrt-engine-build-time.md`](tensorrt-engine-build-time.md) | first-run 2-3 min engine build |
| [`docker-build-no-gpu-mac.md`](docker-build-no-gpu-mac.md) | nvidia/cuda base image can't run on Apple Silicon |

## How to use this folder

- If you're stuck on something weird, look here first.
- If you hit a new gotcha, add a file. Format: problem / repro / fix / refs.

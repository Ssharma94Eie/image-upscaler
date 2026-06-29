# coremltools 9.0 vs torch 2.12 warning

## Problem

On import of `coremltools` you see:

```
WARNING coremltools | Torch version 2.12.1 has not been tested with coremltools.
You may run into unexpected errors. Torch 2.7.0 is the most recent version that
has been tested.
```

## Cause

`coremltools 9.0` was tested against `torch ≤ 2.7.0`. We're on `torch 2.12.1`
(latest). The coremltools maintainers haven't validated this combination.

## Does it matter?

In practice: **no, for inference**. The CoreML engine loads `.mlpackage`
files directly and doesn't touch torch at runtime. The warning is for the
**conversion** path (`mlpackage` → `torchscript` for verification), which
we don't use at runtime — only at model-conversion time.

If you do `python scripts/convert_to_coreml.py` to convert a new model,
you may hit issues. For now we use a pre-converted `.mlpackage`, so this
is a non-blocker.

## Fix

Three options, in order of how invasive they are:

1. **Ignore the warning** (recommended). The runtime path doesn't use torch.
2. Pin torch to 2.7.0 in `requirements-dev.txt` (only affects conversion):
   ```
   torch==2.7.0
   ```
3. Wait for coremltools to release a version validated against 2.12.1.

## How to silence the warning (if the noise bothers you)

```python
import warnings
warnings.filterwarnings("ignore", module="coremltools")
```

Or set env var:

```bash
PYTHONWARNINGS=ignore::UserWarning:coremltools uvicorn app.main:app
```

We don't do either. The warning is informative if anything breaks.

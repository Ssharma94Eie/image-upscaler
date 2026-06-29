# Run on Mac (native, no Docker)

## Why native on Mac?

Docker on macOS cannot pass Metal/ANE into Linux containers. So even if we
*could* build an arm64 image, the inference would fall back to CPU. We
install Python + `coremltools` + `onnxruntime` natively and run with uvicorn.

## Setup (first time)

```bash
cd ~/image-upscaler
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py     # ~110 MB, sha256-verified
```

## Run (dev)

```bash
uvicorn app.main:app --reload --port 8000
```

`--reload` watches `app/` and restarts on save. Doesn't watch `worker/`.

## Run (background, persistent)

```bash
nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 \
  > /tmp/image-upscaler.log 2>&1 &
```

## Verify

```bash
curl -s http://localhost:8000/health | jq
```

Expect `active_providers` to be one of:

- `["RemoteUpscaler"]` — using the worker (if `UPSCALER_REMOTE_WORKER_URL` is set and reachable)
- `["CoreMLExecutionProvider"]` — native ANE
- `["CPUExecutionProvider"]` — pure CPU

## Logs

```bash
tail -f /tmp/image-upscaler.log
```

Set `UPSCALER_LOG_LEVEL=DEBUG` for verbose output (shows tier-selection
reasoning, ONNX Runtime provider list, model load time).

## Stop

```bash
pkill -f 'uvicorn app.main:app'
```

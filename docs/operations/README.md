# Operations

How to run, deploy, update, and verify the system.

## Files

| Doc | What's in it |
|---|---|
| [`run-mac-native.md`](run-mac-native.md) | Run the Mac service natively (no Docker) |
| [`run-worker-vm.md`](run-worker-vm.md) | Deploy and run the worker on the GPU VM |
| [`update.md`](update.md) | Pulling new code and restarting (Mac + VM) |
| [`health-checks.md`](health-checks.md) | Verifying it's actually working |

## TL;DR

```bash
# Mac
cd ~/image-upscaler
source .venv/bin/activate
uvicorn app.main:app --port 8000

# VM
cd ~/image-upscaler/worker
make up             # first time
make update         # every day after
```

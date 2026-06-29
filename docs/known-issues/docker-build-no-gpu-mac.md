# Can't run nvidia/cuda on Apple Silicon

## Problem

On an M-series Mac:

```bash
docker run --rm nvidia/cuda:12.1.1-base nvidia-smi
# docker: Error response from daemon: failed to create task for container:
# failed to create shim task: OCI runtime create failed:
# runc create failed: unable to start container process:
# error during container init: error mounting "nvidia" to rootfs:
# mount program does not support mounting nvidia devices
```

## Cause

Apple Silicon is `linux/arm64`, not `linux/amd64`. The `nvidia-container-runtime`
shim is x86-only. There's no nvidia driver on the Mac.

This is fine — we run the Mac service natively. The CUDA image is only for
the VM.

## What you CAN do on the Mac

- `docker compose --profile default config` — fully validates the YAML
  without trying to run anything
- `docker compose --profile build config --quiet` — same, no execution
- `docker build -f worker/Dockerfile .` — **will likely fail** because the
  base image is amd64-only and the pip install of `onnxruntime-gpu` may try
  to link CUDA. We don't recommend building on the Mac.

## Recommended Mac-side workflow

1. Edit compose / source on the Mac
2. Validate with `docker compose config` (no execution)
3. Push to git
4. Pull on the VM
5. Build + run on the VM

The Makefile's `make update` on the VM is the canonical dev loop. Mac is
for editing and committing.

## Cross-building the worker image

If you really need to build on the Mac for a remote amd64 VM:

```bash
docker buildx create --name cross --use
docker buildx build --platform linux/amd64 \
  -f worker/Dockerfile \
  -t image-upscaler-worker:dev \
  --load .
```

This works but is slow (qemu emulation). Do it on the VM if you can.

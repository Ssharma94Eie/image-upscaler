# Image Upscaler GPU Worker — TensorRT/CUDA backend
#
# Build:  docker build -t image-upscaler-worker -f worker/Dockerfile .
# Run:    docker run --gpus all --rm -p 9000:9000 \
#             -e UPSCALER_MODEL=swinir-l \
#             -v trt-cache:/tmp/trt_cache \
#             image-upscaler-worker
#
# On first run, the SwinIR-L ONNX (~110 MB) is downloaded and TensorRT builds
# an FP16 engine (~2-3 min). Subsequent runs reuse /tmp/trt_cache.

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3-pip \
        curl \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/pip3 /usr/bin/pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps. We pin onnxruntime-gpu to a CUDA-12-compatible build.
#
# The REQS_HASH build arg is set by worker/docker-compose.yml to the sha256 of
# requirements.txt, so changing the deps invalidates the cache automatically.
# Without it we'd risk serving a stale ONNX Runtime build.
ARG REQS_HASH=dev
COPY worker/requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Pull in the Mac-side code so the worker can share image_utils.py.
COPY app/ /app/app/

COPY worker/server.py /app/server.py

# TensorRT engine cache — survives container restarts if mounted externally.
VOLUME ["/tmp/trt_cache"]
ENV PYTHONUNBUFFERED=1 \
    ORT_TENSORRT_CACHE_PATH=/tmp/trt_cache \
    ORT_TENSORRT_FP16_ENABLE=1 \
    UPSCALER_MODEL=swinir-l \
    UPSCALER_MODEL_PATH=/app/models/swinir-realsr-x4.onnx \
    UPSCALER_TRT_CACHE=/tmp/trt_cache

EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -fsS http://localhost:9000/health || exit 1

CMD ["python", "/app/server.py"]

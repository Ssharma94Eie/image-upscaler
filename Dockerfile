# Multi-target Dockerfile for the image upscaler.
#
# Build for NVIDIA (CUDA):
#     docker build -t image-upscaler:cuda --build-arg VARIANT=cuda .
# Build for CPU-only (works anywhere — Mac on Docker Desktop, Linux servers):
#     docker build -t image-upscaler:cpu  --build-arg VARIANT=cpu  .
#
# Run on NVIDIA host:
#     docker run --rm -p 8000:8000 --gpus all image-upscaler:cuda
#
# Apple Silicon Macs:    run natively with `uvicorn` — Docker cannot
# pass Metal through. See README "Run on macOS" section.

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps for pillow (libjpeg / libpng / libwebp)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libjpeg-dev \
        libpng-dev \
        libwebp-dev \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
ARG VARIANT=cpu

# CPU variant uses the small, pure-python onnxruntime wheel.
# CUDA variant requires the larger onnxruntime-gpu wheel which ships CUDA
# runtime stubs; the nvidia/cuda base images already provide the real CUDA
# drivers, so we use slim CUDA here.
RUN if [ "$VARIANT" = "cuda" ]; then \
        pip install --upgrade pip && \
        pip uninstall -y onnxruntime || true && \
        pip install onnxruntime-gpu==1.19.2 ; \
    else \
        pip install --upgrade pip && \
        pip install -r requirements.txt ; \
    fi

COPY app ./app
COPY scripts ./scripts

RUN python scripts/download_model.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

"""Standalone model downloader for the GPU worker.

The actual download + verification logic lives inside ``server.py`` (so the
worker always has a fresh model on first start). This thin CLI is here so
operators can pre-warm a model inside the container without booting the
whole service, e.g.:

    docker compose exec worker-dev python /app/download_model.py
    # or
    docker compose exec worker-dev python /app/download_model.py \\
        --model realesrgan-x4plus

It's also handy in CI to validate that a custom ``UPSCALER_MODEL_URL`` is
reachable before rolling out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``server`` importable when this script is invoked directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from server import _download_if_needed, _resolve_config, WorkerConfig, log  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download the worker model")
    parser.add_argument(
        "--model",
        choices=list({"swinir-l", "realesrgan-x4plus"}),
        default=None,
        help="Override UPSCALER_MODEL for this invocation.",
    )
    args = parser.parse_args()

    if args.model:
        # Mutate the module-level config so _resolve_config picks it up.
        WorkerConfig.model_variant = args.model

    model_path, model_url, model_sha, tile_size, tile_pad, scale = _resolve_config()
    log.info("Downloading model=%s url=%s", WorkerConfig.model_variant, model_url)

    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _download_if_needed(target, model_url, model_sha)
    log.info("Done. %s (%.1f MB)", target, target.stat().st_size / (1024 * 1024))


if __name__ == "__main__":
    main()
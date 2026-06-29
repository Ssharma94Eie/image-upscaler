"""Manually download the Real-ESRGAN-x4plus ONNX model.

Usage:
    python scripts/download_model.py          # from project root
    python -m scripts.download_model          # equivalent, works from anywhere

To pin a different model (e.g. the anime variant):
    UPSCALER_MODEL_URL=https://...my-model.onnx python scripts/download_model.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# Make the `app` package importable when this file is run directly via
# `python scripts/download_model.py` (Python only adds the script's own
# directory to sys.path, not the project root).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402  (import after sys.path tweak)


def main() -> None:
    target = settings.model_path
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and target.stat().st_size > 1024 * 1024:
        print(f"Model already present at {target} ({target.stat().st_size:,} bytes).")
        return

    print(f"Downloading {settings.model_url}")
    print(f"        -> {target}")
    # Stream to a .part file so a partial download never replaces a good model.
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(settings.model_url) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0"))
            downloaded = 0
            chunk = 1024 * 1024
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                downloaded += len(buf)
                if total:
                    print(f"\r  {downloaded / total * 100:5.1f}% ({downloaded:,}/{total:,} bytes)", end="")
        print()

        if settings.model_sha256:
            import hashlib

            h = hashlib.sha256()
            with open(tmp, "rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            actual = h.hexdigest()
            if actual.lower() != settings.model_sha256.lower():
                tmp.unlink(missing_ok=True)
                raise SystemExit(
                    f"\nSha256 mismatch: expected {settings.model_sha256}, got {actual}.\n"
                    f"Downloaded file removed. Check UPSCALER_MODEL_URL."
                )
            print(f"Sha256 OK: {actual}")

        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Done. {target.stat().st_size:,} bytes.")


if __name__ == "__main__":
    main()

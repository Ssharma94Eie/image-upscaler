"""Smoke tests for the image upscaler.

Run with the service started:

    pip install -r requirements-dev.txt
    uvicorn app.main:app &            # in another shell
    python tests/test_smoke.py
"""
from __future__ import annotations

import io

import httpx
from PIL import Image


def test_health() -> None:
    r = httpx.get("http://localhost:8000/health", timeout=10.0)
    r.raise_for_status()
    body = r.json()
    assert body["status"] == "ok"
    assert body["scale"] == 4
    assert len(body["available_providers"]) >= 1
    print("health OK:", body)


def test_upscale_small() -> None:
    # 64x64 RGB gradient — well below the max-image-pixels safety cap.
    img = Image.new("RGB", (64, 64))
    for x in range(64):
        for y in range(64):
            img.putpixel((x, y), (x * 4, y * 4, (x + y) * 2))
    buf = io.BytesIO()
    img.save(buf, "PNG")

    files = {"file": ("tiny.png", buf.getvalue(), "image/png")}
    r = httpx.post("http://localhost:8000/upscale", files=files, timeout=180.0)
    r.raise_for_status()

    assert r.headers["x-scale"] == "4"
    assert int(r.headers["x-width-out"]) == 256
    assert int(r.headers["x-height-out"]) == 256
    out = Image.open(io.BytesIO(r.content))
    print("upscaled OK:", out.size, out.mode)


if __name__ == "__main__":
    test_health()
    test_upscale_small()

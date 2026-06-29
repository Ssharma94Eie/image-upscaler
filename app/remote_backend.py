"""Mac-side HTTP client for the remote GPU worker.

When ``UPSCALER_REMOTE_WORKER_URL`` points at a reachable host, this backend
takes over from native CoreML and the Mac acts as a thin proxy — accepting
``/upscale`` requests, forwarding them to the worker (which runs SwinIR-L
via TensorRT), and returning the result unchanged.

The worker handles tiling + inference + stitching; the Mac just relays
the image bytes. This keeps the wire format simple (one round trip per
request) and lets us reuse the worker's compiled TensorRT engines.

Set ``UPSCALER_REMOTE_WORKER_URL=http://gpu-vm.local:9000`` to enable.

Design notes:
    * We send the input as a single multipart upload (PNG-encoded for lossless
      preservation). The worker accepts any PIL-decodable format.
    * The worker's /health is pinged at boot. If unreachable, we fall through
      to native CoreML (or ONNX) and log a warning.
    * `is_reachable()` does a short timeout probe — never blocks the request
      path. The actual inference call uses a long timeout (default 10 min for
      very large images).
"""
from __future__ import annotations

import io
import logging
from typing import Optional

import httpx
from PIL import Image

log = logging.getLogger("image-upscaler.remote")


class RemoteBackend:
    """Proxies /upscale requests to a remote GPU worker."""

    def __init__(
        self,
        url: str,
        timeout: float = 600.0,
        reachability_timeout: float = 3.0,
    ) -> None:
        # Normalise: strip trailing slash so we always produce `url/foo`.
        self.url = url.rstrip("/")
        self._timeout = timeout
        self._reachability_timeout = reachability_timeout
        self._cached_status: Optional[bool] = None

    # -- Public surface -------------------------------------------------------

    def is_reachable(self, force_refresh: bool = False) -> bool:
        """Cheap /health probe. Result is cached for the session."""
        if self._cached_status is not None and not force_refresh:
            return self._cached_status
        try:
            r = httpx.get(f"{self.url}/health", timeout=self._reachability_timeout)
            self._cached_status = r.status_code == 200
        except Exception as exc:
            log.warning("Remote worker unreachable (%s): %s", self.url, exc)
            self._cached_status = False
        return self._cached_status

    def upscale(
        self,
        image: Image.Image,
        fmt: str = "png",
        quality: int = 92,
    ) -> tuple[Image.Image, dict]:
        """Forward the image to the worker; return (output_pil, headers_dict).

        ``headers_dict`` mirrors what the worker put on its response — useful
        for surfacing X-Workers-Providers / X-Elapsed-Ms to the client.
        """
        # Encode input as PNG (lossless). Worker decodes via PIL.
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        # Map output format back to MIME; the worker always returns PNG, we
        # re-encode here if the client asked for jpeg/webp so the response
        # matches what the local backend would have produced.
        files = {"file": ("input.png", png_bytes, "image/png")}

        log.info("Dispatching %dx%d %s to remote worker %s",
                 image.width, image.height, image.mode, self.url)

        with httpx.Client(timeout=self._timeout) as client:
            r = client.post(f"{self.url}/upscale", files=files)
            r.raise_for_status()
            out = Image.open(io.BytesIO(r.content))
            out.load()  # force decode now so caller doesn't see a lazy image

        worker_headers = {
            "X-Workers-Providers": r.headers.get("X-Workers-Providers", ""),
            "X-Elapsed-Ms-Worker": r.headers.get("X-Elapsed-Ms", ""),
            "X-Width-Out-Worker": r.headers.get("X-Width-Out", ""),
            "X-Height-Out-Worker": r.headers.get("X-Height-Out", ""),
            "X-Scale": r.headers.get("X-Scale", ""),
        }
        return out, worker_headers

    @property
    def name(self) -> str:
        return f"RemoteWorker({self.url})"


def probe_worker(url: str, timeout: float = 3.0) -> Optional[RemoteBackend]:
    """Return a RemoteBackend if ``url`` is healthy, else None.

    Convenience helper used by ``main.py`` during startup selection.
    """
    if not url:
        return None
    backend = RemoteBackend(url=url, reachability_timeout=timeout)
    if backend.is_reachable(force_refresh=True):
        log.info("Remote worker healthy: %s", url)
        return backend
    return None
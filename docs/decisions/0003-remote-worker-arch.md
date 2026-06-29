# 0003 — Mac dispatcher + GPU VM worker (split services)

**Status:** accepted
**Date:** 2026-06-29
**Supersedes:** —
**Superseded by:** —

## Context

We have a MacBook (Apple Silicon) and an NVIDIA-enabled VM (RTX 3070).
Options for where the inference runs:

1. **Mac only** — current CoreML path. Fast, but slower than a real GPU on
   large / 4× SwinIR-L jobs.
2. **VM only** — direct call from the user to the VM. Loses Mac-side
   niceties (image preview, easy CLI).
3. **Mac dispatcher → VM worker** — the Mac stays the front door and
   forwards to the VM over HTTP. Mac falls back to CoreML if the VM is down.

## Decision

**Option 3: split services.** The Mac runs `app/main.py` (port 8000) as a
3-tier backend selector; the VM runs `worker/server.py` (port 9000) as a
plain HTTP inference service. The two are independent FastAPI apps that
share `app/image_utils.py` (the Mac bind-mounts it into the worker via
`worker/docker-compose.yml`).

## Consequences

- ✅ One canonical API on the Mac (curl `localhost:8000` works regardless of
  what's actually running the inference)
- ✅ Mac falls back to CoreML if the VM is unreachable (transparent)
- ✅ VM can be restarted without affecting the Mac client
- ✅ Either side can scale independently
- ❌ Two services to operate
- ❌ One network hop (~10-50 ms LAN, ~5 ms VPN)
- ❌ Need to keep `image_utils.py` backward compatible (worker depends on it)

## Alternatives considered

- **Direct client-to-VM** — no Mac service at all. Loses the fallback to
  CoreML, and the user has to remember two URLs.
- **VM-mounted shared filesystem (NFS)** — Mac would write the input, VM
  would watch, etc. Way more moving parts than HTTP.
- **gRPC** — slightly faster, but no win for our payload sizes (PNG,
  1-20 MB). HTTP+multipart is fine and easier to debug with curl.

## Implementation notes

- WireGuard or Tailscale between Mac and VM (not public internet)
- Multipart upload, PNG response — works with any HTTP client
- Worker headers (`x-providers`, `x-elapsed-ms`) are surfaced to the caller
  via `X-Worker-*` response headers from the Mac
- See `architecture/worker.md` for the worker design

# Health checks

How to tell if the system is working, and which layer is broken when it
isn't.

## Three layers to check

| Layer | URL / command | What "healthy" looks like |
|---|---|---|
| VM worker | `curl http://gpu-vm:9000/health` | `status: ok`, `providers: ["TensorrtExecutionProvider", ...]` |
| Mac service | `curl http://localhost:8000/health` | `status: ok`, `model_loaded: true` |
| Mac → VM dispatch | `curl -X POST -F 'file=@x.png' http://localhost:8000/upscale -o out.png && file out.png` | `out.png` is a valid PNG, ~4× the input dims |

## Layer 1: VM worker

```bash
$ curl -s http://gpu-vm:9000/health | jq
{
  "status": "ok",
  "model": "swinir-l",
  "providers": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
  "scale": 4,
  "tile_size": 256
}
```

If `status != "ok"`, check:

```bash
docker ps                                    # is the container running?
docker logs --tail=200 image-upscaler-worker-dev
make status    # from worker/
```

## Layer 2: Mac service

```bash
$ curl -s http://localhost:8000/health | jq
{
  "status": "ok",
  "model_loaded": true,
  "active_providers": ["RemoteUpscaler"],
  "available_providers": ["RemoteUpscaler", "CoreMLExecutionProvider", "CPUExecutionProvider"],
  "tile_size": 256,
  "scale": 4
}
```

`active_providers[0]` is what you should look at:

- `"RemoteUpscaler"` → Mac is forwarding to VM. Check Layer 1 if `/upscale` fails.
- `"CoreMLExecutionProvider"` → Mac is running locally. No VM involved.
- `"CPUExecutionProvider"` → Mac is running on CPU. Slow but works.

## Layer 3: end-to-end

```bash
# Make a 100×100 test PNG
python -c "from PIL import Image; Image.new('RGB', (100, 100), 'red').save('/tmp/in.png')"

# Time the request
time curl -X POST -F 'file=@/tmp/in.png' http://localhost:8000/upscale -o /tmp/out.png

# Verify output
file /tmp/out.png
python -c "from PIL import Image; print(Image.open('/tmp/out.png').size)"
# Expect: (400, 400)
```

## Common failure modes

| Symptom | Likely cause | Fix |
|---|---|---|
| Mac `active_providers: ["CPUExecutionProvider"]` | No CoreML package, no remote URL | Drop a `.mlpackage` in `models/` or set `UPSCALER_REMOTE_WORKER_URL` |
| Mac `active_providers: ["CoreMLExecutionProvider"]` but I want remote | Worker unreachable | Check VM is up, port 9000 open, no firewall |
| `curl http://gpu-vm:9000/health` times out | VM down or wireguard down | `ssh gpu-vm`, `docker ps`, `docker logs` |
| `curl /upscale` returns 502 with "worker unreachable" | VM was up at startup but is now down | Restart Mac service (or implement per-request fallback) |
| Worker `status: "warming"` or healthcheck failing | First start, TRT engine compiling | Wait 3 min, then check again |
| `onnxruntime.capi.onnxruntime_pybind11_state.Fail: [ONNXRuntimeError] : 1 : FAIL : Failed to allocate memory` | Tile too big for VRAM | Reduce `UPSCALER_TILE_SIZE` |

## Where the logs are

| Component | Where |
|---|---|
| Mac service | `/tmp/image-upscaler.log` (or wherever you redirected) |
| VM worker | `docker logs image-upscaler-worker-dev` (or `make logs`) |
| TRT engine build | inside `docker logs`, look for `Building TensorRT engine` |
| Model download | inside `docker logs`, look for `Downloading` + SHA256 lines |

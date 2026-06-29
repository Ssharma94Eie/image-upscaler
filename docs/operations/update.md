# Update workflow

Pulling new code and picking it up without rebuilding the image.

## Mac side

```bash
cd ~/image-upscaler
git pull --ff-only
# uvicorn --reload picks up app/ changes automatically
# If requirements.txt changed:
source .venv/bin/activate && pip install -r requirements.txt
# If models changed:
python scripts/download_model.py
```

`--reload` watches `app/` and `scripts/`. Restart manually if you change
`app/config.py` or `requirements.txt`.

## VM (worker) — the recommended way

```bash
cd ~/image-upscaler/worker
make update
# Equivalent to:
#   git pull --ff-only
#   docker compose restart worker-dev
#   docker compose logs -f --tail=100 worker-dev
```

`make update` is the canonical "I just changed something on the VM" command.
Bind mounts pick up the new `server.py` and `app/image_utils.py` on
container restart. No image rebuild.

## When you DO need to rebuild the image

- `worker/requirements.txt` changed → `make rebuild` (passes `--no-cache`
  so the `pip install` layer is rebuilt)
- `worker/Dockerfile` changed → `make rebuild`
- Switching Python version → `make rebuild`

The `REQS_HASH` build arg in the Dockerfile is the cache-busting key.
Compose's build config:

```yaml
build:
  context: ..
  dockerfile: worker/Dockerfile
  args:
    REQS_HASH: dev    # bump this when requirements.txt changes
```

If you change `requirements.txt` but forget to bump `REQS_HASH`, the build
will reuse the cached `pip install` layer and your new deps won't install.

## Rolling back

```bash
git log --oneline -5         # find a good commit
git checkout <commit>        # or: git reset --hard <commit>
cd worker
make restart                # bind mounts pick up the rollback
```

If you rolled back a requirements bump, also `make rebuild`.

## Both sides in one go (push from your dev box)

```bash
# On Mac
git push

# On VM
make update                 # pulls + restarts

# On Mac (if you also need to restart the service)
pkill -f 'uvicorn app.main:app'
nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 \
  > /tmp/image-upscaler.log 2>&1 &
```

If you're using `uvicorn --reload`, you don't even need to restart on the
Mac — the file watcher will pick it up.

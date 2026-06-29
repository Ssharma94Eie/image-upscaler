# Documentation

This folder is the project's memory. Every meaningful decision, trade-off, and
session outcome is recorded here so future-us can answer the questions:

1. **Why this, not that?** → [`decisions/`](decisions/README.md)
2. **What are we building?** → [`architecture/`](architecture/README.md)
3. **What did we build last / in order?** → [`sessions/`](sessions/README.md)
4. **What's the current state right now?** → [`status.md`](status.md)
5. **How do I run/deploy/maintain it?** → [`operations/`](operations/README.md)
6. **What's broken / risky / unresolved?** → [`known-issues/`](known-issues/README.md)

---

## Index

### Live snapshot

- [`status.md`](status.md) — one-page "where are we right now" (features, stack, run commands, blockers)

### Architecture

- [`architecture/README.md`](architecture/README.md) — index
- [`architecture/overview.md`](architecture/overview.md) — system diagram, components, data flow
- [`architecture/backend-selector.md`](architecture/backend-selector.md) — 3-tier backend picker (remote → native_coreml → onnx)
- [`architecture/worker.md`](architecture/worker.md) — remote GPU worker (SwinIR-L on RTX 3070 via TensorRT)
- [`architecture/models.md`](architecture/models.md) — supported models, weights, where they live
- [`architecture/tiles.md`](architecture/tiles.md) — tiling / padding / reassembly scheme

### Decisions (ADRs — Architecture Decision Records)

- [`decisions/README.md`](decisions/README.md) — index + template
- [`decisions/0001-onnx-runtime-over-pytorch-direct.md`](decisions/0001-onnx-runtime-over-pytorch-direct.md) — why ONNX Runtime at runtime
- [`decisions/0002-swinir-l-as-default.md`](decisions/0002-swinir-l-as-default.md) — default model choice
- [`decisions/0003-remote-worker-arch.md`](decisions/0003-remote-worker-arch.md) — Mac dispatcher + GPU VM worker
- [`decisions/0004-tensorrt-fp16-on-rtx-3070.md`](decisions/0004-tensorrt-fp16-on-rtx-3070.md) — TensorRT FP16 on consumer GPU
- [`decisions/0005-three-tier-backend-priority.md`](decisions/0005-three-tier-backend-priority.md) — backend selector order

### Session logs (chronological)

- [`sessions/README.md`](sessions/README.md) — index, in reverse-chronological order
- [`sessions/2026-06-29-remote-gpu-worker.md`](sessions/2026-06-29-remote-gpu-worker.md) — built remote worker, compose, Makefile

### Operations (runbooks)

- [`operations/README.md`](operations/README.md) — index
- [`operations/run-mac-native.md`](operations/run-mac-native.md) — Apple Silicon dev run
- [`operations/run-worker-vm.md`](operations/run-worker-vm.md) — GPU VM deploy + dev workflow
- [`operations/update.md`](operations/update.md) — pulling new code & restarting
- [`operations/health-checks.md`](operations/health-checks.md) — verifying it's working

### Known issues & gotchas

- [`known-issues/README.md`](known-issues/README.md) — index
- [`known-issues/pydantic-env-var-naming.md`](known-issues/pydantic-env-var-naming.md) — `UPSCALER_REMOTE_WORKER_URL` vs `UPSCALER_REMOTE_WORKER`
- [`known-issues/coremltools-torch-version.md`](known-issues/coremltools-torch-version.md) — `coremltools 9.0` warns about `torch 2.12.1`
- [`known-issues/tensorrt-engine-build-time.md`](known-issues/tensorrt-engine-build-time.md) — first run takes 2-3 min, healthcheck `start_period` must be ≥ 3m
- [`known-issues/docker-build-no-gpu-mac.md`](known-issues/docker-build-no-gpu-mac.md) — `nvidia/cuda` base image can't run on Apple Silicon, but `docker compose config` works

---

## Conventions

- **Markdown is the source of truth.** If something is in a code comment but
  not in `docs/`, it doesn't count. If something is in `docs/`, it counts.
- **ADRs are immutable once accepted.** Superseded ADRs get a
  "Superseded by ADR-NNNN" banner; they are not edited.
- **Session logs are append-only.** New session = new file, never edit a
  closed session. (If something is wrong, write a correction at the top.)
- **`status.md` is mutable.** It's the only doc that should change daily.
- **Code blocks** in docs use 4-backtick fences so they nest cleanly.
- **File links** are repo-relative (`architecture/worker.md`), not absolute.

---

## When to add a new doc

| You… | Add… |
|---|---|
| Made a non-obvious choice between options | New ADR in `decisions/` (next number) |
| Built/finished a chunk of work | New session log in `sessions/` (today's date) |
| Discovered a non-trivial gotcha or bug | New entry in `known-issues/` |
| Finished a feature | New file in `architecture/` (or update existing) |
| Found a new way to run/operate it | New runbook in `operations/` |
| Want to know "where are we?" | Read [`status.md`](status.md) |

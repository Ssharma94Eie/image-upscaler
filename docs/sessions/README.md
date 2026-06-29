# Session logs

What we built, in what order, with what tradeoffs visible at the time. Newest
first.

## Why these exist

- When you come back to a project after 3 weeks, "what did I do last?" is
  surprisingly hard to answer from git log alone.
- ADRs record *why* a decision was made. Sessions record *what we built*
  leading up to that decision.
- Status (`status.md`) is mutable. Sessions are append-only.

## Index

- [2026-06-29 — Remote GPU worker](2026-06-29-remote-gpu-worker.md) — built
  `worker/server.py`, `Dockerfile`, `docker-compose.yml`, `Makefile`. Stub
  worker end-to-end verified. ADRs 0003-0005.
- 2026-06-28 — Backend selector + CoreML — (TODO: write this up) added
  3-tier backend, native CoreML engine, ADRs 0001, 0002.
- 2026-06-27 — Project bootstrap — (TODO: write this up) initial repo,
  FastAPI scaffold, ONNX Runtime CPU path.

## When to add a session

- You finished a discrete chunk of work (a new file, a new profile, a fix
  that took > 30 min)
- You made or formalized a non-obvious decision
- You discovered a non-trivial gotcha worth recording

A session log should answer:

1. What was I trying to do?
2. What did I build / change?
3. What tradeoffs were visible at the time?
4. What's still left?
5. What ADRs / known-issues did this session create or update?

# Decisions (ADRs)

Architecture Decision Records. The "why this, not that" docs.

## Format

Each ADR is a single Markdown file. Numbered sequentially, never edited once
accepted (use a "Superseded by" banner instead).

## Template

```markdown
# NNNN — <title>

**Status:** accepted | superseded
**Date:** YYYY-MM-DD
**Supersedes:** NNNN (if any)
**Superseded by:** NNNN (if any)

## Context
<What's the question? What constraints? What alternatives were on the table?>

## Decision
<What we picked. One sentence is fine.>

## Consequences
<What gets better. What gets worse. What we give up.>

## Alternatives considered
<Why not the others? One line each.>
```

## Index

| # | Title | Status |
|---|---|---|
| [0001](0001-onnx-runtime-over-pytorch-direct.md) | ONNX Runtime over PyTorch direct | accepted |
| [0002](0002-swinir-l-as-default.md) | SwinIR-L as default worker model | accepted |
| [0003](0003-remote-worker-arch.md) | Mac dispatcher + GPU VM worker (split services) | accepted |
| [0004](0004-tensorrt-fp16-on-rtx-3070.md) | TensorRT FP16 on consumer RTX 3070 | accepted |
| [0005](0005-three-tier-backend-priority.md) | 3-tier backend priority (remote → coreml → onnx) | accepted |

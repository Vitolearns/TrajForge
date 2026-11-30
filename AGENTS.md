# TrajForge Agent Entry

## Reading Order
1. Read `README.md` for public scope and current verification status.
2. Read `docs_local/handoff.md` for active environment state, evidence, and next task ID.
3. Read `docs_local/design/architecture.md` and `docs_local/roadmap.md` before changing core interfaces.

## Engineering Guardrails
- Keep `src/trajforge/` completely decoupled from `nuplan-devkit`, `mmcv`, `pytorch-lightning`, and legacy custom CUDA ops (`THC/THCAtomics.cuh`).
- Every new module must be testable on CPU without weights or CARLA (`pytest -q`).
- Never commit checkpoints, ONNX/TensorRT engines, raw datasets, or `docs_local/` to Git.
- Every performance or safety number placed in `README.md` or `docs/validation.md` must come from a reproducible command recorded with hardware, precision, and software versions.
- Prefer minimal, well-scoped diffs; run `pytest` after every meaningful edit.

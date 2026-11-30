# Third-Party Notices

TrajForge is an independent, inference- and safety-focused re-implementation and engineering
extension inspired by open-source autonomous driving research.

## Upstream References

- **SparseDriveV2** (`swc-17/SparseDriveV2`), licensed under the Apache License, Version 2.0.
  - Paper: Wenchao Sun et al., *"SparseDriveV2: Scoring is All You Need for End-to-End Autonomous Driving"*, ECCV 2026 (`arXiv:2603.29163`).
  - TrajForge provides a clean-room PyTorch/ONNX-exportable implementation of factorized path-velocity scoring and deformable multi-view sampling compatible with publicly released SparseDriveV2 checkpoints, without bundling `nuplan-devkit`, `mmcv`, or legacy custom CUDA extensions.
- **NAVSIM** (`autonomousvision/navsim`), licensed under the Apache License, Version 2.0.
- **Bench2Drive** (`Thinklab-SJTU/Bench2Drive`), licensed under the Apache License, Version 2.0.

# TrajForge

**A TensorRT-accelerated, safety-guarded end-to-end driving planner with closed-loop latency verification.**

[Architecture](#architecture) · [Quick Start](#quick-start) · [Status](#status) · [简体中文](README.zh-CN.md)

---

## Why TrajForge?

Scoring-based end-to-end planners such as **SparseDriveV2** (ECCV 2026) achieve strong planning quality with a lightweight 50.4M ResNet-34 backbone by factorizing dense trajectory vocabularies into geometric paths (`1024`) and velocity profiles (`256`). Research codebases typically couple heavy training frameworks, custom CUDA extensions that break on modern GPUs or TensorRT export, unconstrained learned argmax selection, and synchronous simulation that masks inference latency.

TrajForge rebuilds this paradigm into a standalone, deployment-oriented engineering stack:

- **Zero-Custom-Op PyTorch Core:** Clean re-implementation of factorized path/velocity scoring and multi-view deformable aggregation using ONNX-native `F.grid_sample` with exact `(0, 1)` boundary parity to the CUDA kernel and level-wise accumulation.
- **Explicit Safety Guard (`SafetyGuard`):** Filters and re-ranks fine-grained trajectory candidates with physical kinematic limits (speed, lateral acceleration, jerk), conservative risk floors on predicted safety sub-scores, temporal hysteresis, and deterministic emergency braking fallback.
- **TensorRT FP16 / INT8 Runtime *(in progress)*:** Static-shape ONNX export, TensorRT engine build, per-stage latency breakdown, and precision alignment checks (Top-1 match rate & L2 drift).
- **Latency-in-the-Loop Verification (`LatencyClosedLoopWrapper`):** Injects real measured inference delay and camera frame drops into closed-loop stepping to quantify how lower latency translates directly into collision avoidance.

## Architecture

```text
Multi-View Images (3x256x512) + Ego Status (8D) + Projection Matrices
        |
        v
ResNet-34 + FPN Backbone  -->  4-Level Multi-View Features
        |
        v
Factorized Coarse-to-Fine Decoder (Zero Custom CUDA Ops)
  |- Path Branch:     1024 -> 128 -> 20 paths  (ONNX-native Deformable GridSample)
  |- Velocity Branch:  256 ->  64 -> 10 speeds (Cross-Attn on high-level features)
  `- Fine Scoring:     20 x 10 = 200 trajectories -> 8 EPDMS safety/comfort logits
        |
        v
SafetyGuard (Kinematic Limits + Risk Floors + Hysteresis + Emergency Fallback)
        |
        v
Latency-in-the-Loop Closed-Loop Harness (Synthetic Kinematic / NAVSIM v2 / CARLA)
```

## Quick Start

Run the CPU unit test suite immediately with zero checkpoints or GPU required:

```bash
cd trajforge
pytest
```

## Status

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Standalone PyTorch core, ONNX-native deformable sampling, `SafetyGuard`, `LatencyClosedLoopWrapper`, CPU tests & CI | Implemented |
| **M1** | RTX 5090 (CUDA 12.8) environment + upstream `SparseDriveV2` checkpoint parity verification | Next |
| **M2** | ONNX export + TensorRT FP16/INT8 engines + latency & quantization drift benchmarks | Planned |
| **M3** | NAVSIM v2 EPDMS & `SafetyGuard` ablation report | Planned |
| **M4** | CARLA 0.9.15 Bench2Drive closed-loop Latency-in-the-Loop evaluation | Planned |

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE.md](NOTICE.md) for upstream academic attributions.

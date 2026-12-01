# TrajForge

**A TensorRT-accelerated, safety-guarded end-to-end driving planner with closed-loop latency verification.**

[Architecture](#architecture) · [Benchmarks](#rtx-5090-benchmarks) · [Quick Start](#quick-start) · [Validation](docs/validation.md) · [简体中文](README.zh-CN.md)

---

## Why TrajForge?

Scoring-based end-to-end planners such as **SparseDriveV2** (ECCV 2026) achieve strong planning quality with a lightweight 50.9M ResNet-34 backbone by factorizing dense trajectory vocabularies into geometric paths (`1024`) and velocity profiles (`256`). Research codebases typically couple heavy training frameworks (`nuplan-devkit`, `mmcv`, `pytorch-lightning`), legacy CUDA extensions (`THC/THCAtomics.cuh`) that break on modern CUDA 12.8+ / Blackwell GPUs or ONNX/TensorRT export, unconstrained argmax selection, and synchronous simulation that masks inference latency.

TrajForge rebuilds this paradigm into a standalone, deployment-oriented engineering stack:

- **Zero-Custom-Op PyTorch Core:** Clean re-implementation of factorized path/velocity scoring and multi-view deformable aggregation using ONNX-native `F.grid_sample` with `8.79e-07` numerical parity to the CUDA kernel, level-wise memory accumulation, and `strict=True` (`0` missing / `0` unexpected) compatibility with public `SparseDriveV2` weights.
- **FP16-Safe TensorRT 10.16 Runtime:** Eliminates behind-camera `±Inf -> GridSample NaN` overflow under TensorRT FP16, reaching **`19.87 ms` (`50.32 Hz`, 10.67× speedup)** on an RTX 5090 Laptop GPU with **`0 NaN`** and **`6.8 mm`** mean L2 drift across 20 runs.
- **Explicit Safety Guard (`SafetyGuard`):** Filters and re-ranks fine-grained trajectory candidates using learned EPDMS risk floors, physical kinematic bounds (speed, accel/decel, lateral accel, jerk), swept-segment obstacle clearance, temporal hysteresis, and deterministic emergency braking fallback.
- **Latency-in-the-Loop Verification (`LatencyClosedLoopWrapper`):** Injects measured inference latency and frame drops into closed-loop stepping to quantify how runtime speedup directly prevents cut-in collisions.

## Architecture

```text
Multi-View Images (3x256x512) + Ego Status (8D) + Projection Matrices
        |
        v
ResNet-34 + FPN Backbone  -->  4-Level Multi-View Features
        |
        v
Factorized Coarse-to-Fine Decoder (Zero Custom CUDA Ops, FP16-Safe)
  |- Path Branch:     1024 -> 128 -> 20 paths  (ONNX-native Deformable GridSample)
  |- Velocity Branch:  256 ->  64 -> 10 speeds (Cross-Attn on high-level features)
  `- Fine Scoring:     20 x 10 = 200 trajectories -> 8 EPDMS safety/comfort logits
        |
        v
SafetyGuard (Risk Floors + Kinematics + Swept Clearance + Hysteresis + Fallback)
        |
        v
Latency-in-the-Loop Closed-Loop Harness (Synthetic Cut-In / NAVSIM v2 / CARLA)
```

## RTX 5090 Benchmarks

Measured on **NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)**, WSL2 Ubuntu 24.04, `PyTorch 2.11.0+cu128`, `TensorRT 10.16.1.11`, static `B=1` (`50.88M` params, official `sparsedrive_navsimv2_90p3.ckpt`, 30 warmup + 150 timed runs). Full methodology and FP16 `NaN` root-cause analysis in [docs/validation.md](docs/validation.md).

| Backend | Precision | Mean (ms) | P95 (ms) | Throughput | Speedup | Engine Size | NaN (20 runs) | Mean L2 Drift | Cut-In LitL Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| PyTorch Eager | FP32 | 212.01 | 217.48 | 4.72 Hz | 1.00× | — | 0 | 0.0000 m | Collided @ 1.50 s (`2.11 m`) |
| PyTorch AMP | FP16 | 209.64 | 214.47 | 4.77 Hz | 1.01× | — | 0 | 0.0514 m | — |
| TensorRT 10.16 | FP32 | 27.55 | 28.76 | 36.30 Hz | 7.70× | 248.0 MB | 0 | 0.0485 m | Safe (`3.12 m` min clearance) |
| **TensorRT 10.16** | **FP16** | **19.87** | **21.65** | **50.32 Hz** | **10.67×** | **116.1 MB** | **0** | **0.0068 m** | **Safe (`3.12 m` min clearance)** |

## Quick Start

Run the CPU unit test suite immediately with zero checkpoints or GPU required:

```bash
cd trajforge
pytest
```

Run full RTX 5090 checkpoint parity, ONNX export, TensorRT engine build, and benchmark:

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
```

## Status

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Standalone PyTorch core, ONNX-native deformable sampling, `SafetyGuard`, `LatencyClosedLoopWrapper`, CPU tests & CI | Completed |
| **M1** | RTX 5090 (CUDA 12.8) environment + upstream `SparseDriveV2` `strict=True` checkpoint parity verification | Completed |
| **M2** | Static ONNX export + TensorRT 10.16 FP32/FP16 engines + FP16 `NaN` fix + latency & LitL benchmark report | Completed |
| **M3** | NAVSIM v2 offline replay comparing raw argmax vs. `SafetyGuard` and FP32 vs. TensorRT FP16/INT8 | Next |
| **M4** | CARLA 0.9.15 Bench2Drive closed-loop Latency-in-the-Loop evaluation & BEV visualization assets | Planned |

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE.md](NOTICE.md) for upstream academic attributions.

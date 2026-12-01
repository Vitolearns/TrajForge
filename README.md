# TrajForge

**A TensorRT-accelerated, safety-guarded end-to-end driving planner verified on real NAVSIM v2 scenes and closed-loop latency benchmarks.**

[Visual Replay](#real-world-replay) · [Architecture](#architecture) · [Benchmarks](#real-world-navsim-v2-benchmarks) · [Quick Start](#quick-start) · [Validation Report](docs/validation.md) · [简体中文](README.zh-CN.md)

---

## Real-World Replay

Synchronized 3-camera NAVSIM v2 input (`CAM_L0 | CAM_F0 | CAM_R0`), BEV 200-candidate EPDMS heatmap, real 3D obstacle boxes, PyTorch FP32 / TensorRT FP16 / INT8-Mixed trajectories vs. human expert GT, and `SafetyGuard` override diagnostics:

![TrajForge Real-World Replay](assets/real_scene_safety_override.png)

<details>
<summary>More real-world scenes (Urban Multi-Agent Cruise & Dense Traffic Interaction)</summary>

![Urban Multi-Agent Cruise](assets/real_scene_urban_cruise.png)
![Dense Traffic Interaction](assets/real_scene_dense_traffic.png)

</details>

---

## Why TrajForge?

Scoring-based end-to-end planners such as **SparseDriveV2** (ECCV 2026) achieve strong planning quality with a lightweight 50.9M ResNet-34 backbone by factorizing dense trajectory vocabularies into geometric paths (`1024`) and velocity profiles (`256`). Research codebases typically couple heavy training frameworks (`nuplan-devkit`, `mmcv`, `pytorch-lightning`), legacy CUDA extensions (`THC/THCAtomics.cuh`) that break on CUDA 12.8+ / Blackwell GPUs or ONNX/TensorRT export, unconstrained argmax selection, and synchronous simulation that masks inference latency.

TrajForge rebuilds this paradigm into a standalone, deployment-oriented engineering stack:

- **Zero-Custom-Op PyTorch Core:** Clean re-implementation of factorized path/velocity scoring and multi-view deformable aggregation using ONNX-native `F.grid_sample` with `8.79e-07` numerical parity to the CUDA kernel, level-wise memory accumulation, and `strict=True` (`0` missing / `0` unexpected) compatibility with public `SparseDriveV2` weights.
- **FP16-Safe & Sensitivity-Aware INT8 TensorRT 10.16 Runtime:** Diagnosed and eliminated behind-camera `±Inf -> GridSample NaN` overflow under TensorRT FP16, reaching **`19.02 ms` (`52.56 Hz`, `11.02x` speedup)** on real NAVSIM v2 scenes with **`0 NaN`** and `0.645 m` ADE@2s (`+9 mm` vs. FP32). Built a zero-`pycuda` INT8 entropy calibrator and sensitivity-aware mixed-precision fallback that recovers pure-INT8 accuracy collapse (`ADE@2s: 0.964 m -> 0.646 m`) at **`89.3 MB`** engine size.
- **Receding-Horizon Dynamic `SafetyGuard`:** Filters and re-ranks 200 fine candidates using learned EPDMS risk floors, physical kinematic bounds, sub-step **constant-velocity (CV) 3D OBB clearance** (2.0 s hard gate + 4.0 s soft clearance penalty, `2.73 ms` CPU), temporal hysteresis, and deterministic braking fallback. On 70 real NAVSIM v2 scenes, it achieves **`0.0%` real dynamic GT collisions**, **`0.0%` kinematic violations**, **`0.0%` false fallbacks**, cuts peak jerk by **`13.2%`** (`2.81 -> 2.44 m/s³`), and improves ADE@2s (`0.645 m -> 0.632 m`).
- **Latency-in-the-Loop Verification (`LatencyClosedLoopWrapper`):** Injects measured inference latency and frame drops into closed-loop stepping to quantify how runtime speedup directly prevents cut-in collisions (`212.0 ms` PyTorch collision at `1.50 s` vs. `19.9 ms` TensorRT safe stop with `3.12 m` clearance).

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
Verification Stack: 70 Real NAVSIM v2 Scenes | LitL Closed-Loop Cut-In | CPU CI
```

## Real-World NAVSIM v2 Benchmarks

Measured on **NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)**, WSL2 Ubuntu 24.04, `PyTorch 2.11.0+cu128`, `TensorRT 10.16.1.11`, static `B=1` (`50.88M` params, official `sparsedrive_navsimv2_90p3.ckpt`). Evaluated on **70 independent real driving scenes** (Boston, Pittsburgh, Singapore) with INT8 calibrated on 32 held-out real scenes. Full ablation tables and FP16/INT8 engineering case studies in [docs/validation.md](docs/validation.md).

### Multi-Precision Latency & Real-Road Planning Accuracy

| Backend | Precision | Mean (ms) | P95 (ms) | Throughput | Speedup | Engine Size | NaN (70 scenes) | Top-1 Match | Human GT ADE@2s | Pred EPDMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.77 Hz | 1.00× | — | 0 | 100.0% | 0.636 m | 12.847 |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.78 Hz | 7.92× | 248.0 MB | 0 | 100.0% | 0.636 m | 12.848 |
| **TensorRT 10.16** | **FP16 (Recommended)** | **19.02** | **19.24** | **52.56 Hz** | **11.02×** | **116.1 MB** | **0** | **82.9%** | **0.645 m** | **12.848** |
| TensorRT 10.16 | INT8 Pure (Full-Graph) | 35.29 | 35.86 | 28.33 Hz | 5.94× | 178.1 MB | 0 | 0.0% | 0.964 m | 7.978 |
| **TensorRT 10.16** | **INT8 Mixed (Fallback)** | **22.02** | **22.48** | **45.41 Hz** | **9.52×** | **89.3 MB** | **0** | **10.0%** | **0.646 m** | **12.856** |

### Real-World `SafetyGuard` Ablation (70 Scenes, TensorRT FP16)

| Policy | Human GT ADE@2s | Real Dyn GT Coll. (2s) | CV Coll. (4s) | Kinematic Violations | Mean Peak Jerk | Override Rate | Fallback Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Argmax | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% | 0.0% |
| `SafetyGuard (Kin + Risk)` | 0.634 m | 1.4% | 15.7% | **0.0%** | 2.52 m/s³ | 10.0% | **0.0%** |
| `SafetyGuard (Static 3D Box, 4s)` | 0.998 m | **0.0%** | 5.7% | **0.0%** | 2.86 m/s³ | 27.1% | 11.4% |
| `SafetyGuard (Dynamic CV, 4s Hard)` | 0.905 m | **0.0%** | **2.9%** | **0.0%** | 2.74 m/s³ | 28.6% | 8.6% |
| **`SafetyGuard (Receding-Horizon CV)`** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | 24.3% | **0.0%** |

## Quick Start

Run the CPU unit test suite immediately with zero checkpoints or GPU required (`15` tests):

```bash
cd trajforge
pytest
```

Run full RTX 5090 checkpoint parity, ONNX export, TensorRT FP32/FP16/INT8 benchmarks, and real NAVSIM v2 replay:

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150
```

## Status

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Standalone PyTorch core, ONNX-native deformable sampling, `SafetyGuard`, `LatencyClosedLoopWrapper`, CPU tests & CI | Completed |
| **M1** | RTX 5090 (CUDA 12.8) environment + upstream `SparseDriveV2` `strict=True` checkpoint parity verification | Completed |
| **M2** | Static ONNX export + TensorRT 10.16 FP32/FP16 engines + FP16 `NaN` fix + latency & LitL cut-in report | Completed |
| **M3** | 70 real NAVSIM v2 scenes evaluation: FP32/FP16/INT8 PTQ sensitivity fallback + `SafetyGuard` ablation + multi-view/BEV replay assets | Completed |
| **M4a** | Receding-horizon constant-velocity 3D dynamic obstacle avoidance (`0.0%` real dynamic collisions, `0.0%` false fallbacks, `0.632 m` ADE@2s) & vanished-track data sanitization | Completed |
| **M4b** | Optional: CARLA 0.9.15 Bench2Drive closed-loop SiL integration | Future |

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE.md](NOTICE.md) for upstream academic attributions.

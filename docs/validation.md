# TrajForge Validation Report

All numbers on this page are measured directly from reproducible scripts in this repository and archived in [`results/runtime_benchmark.json`](../results/runtime_benchmark.json).

## 1. Test Environment & Model Configuration

| Field | Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5090 Laptop GPU (24 GB VRAM, Blackwell `sm_120`) |
| **OS / Kernel** | Ubuntu 24.04.5 LTS on WSL2 (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`) |
| **Software Stack** | Python `3.12.3`, PyTorch `2.11.0+cu128`, CUDA `12.8`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, TensorRT `10.16.1.11` |
| **Model & Checkpoint** | `TrajForgePlanner` (`50.88M` params) loaded with upstream `sparsedrive_navsimv2_90p3.ckpt` (`strict=True`, `0` missing / `0` unexpected keys) + `path_1024.npy`, `velocity_256.npy`, `trajectory_1024_256.npz` |
| **Static Input Signature** | `B=1`, `imgs=[1, 3, 3, 256, 512]`, `status_feature=[1, 8]`, `projection_mat=[1, 3, 4, 4]`, `image_wh=[1, 3, 2]` |
| **Timing Protocol** | 30 warmup iterations + 150 timed iterations using CUDA Events (`torch.cuda.Event`) on a dedicated non-default CUDA stream for TensorRT |

Reproduce command:

```bash
.venv/bin/python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
```

---

## 2. Zero-Custom-Op Numerical & Export Parity

- **Deformable Sampling vs. CUDA Kernel Reference (`tests/test_deformable_sampling.py`):**
  - Pure PyTorch `F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)` with strict `(0, 1)` open-interval validity masking and per-FPN-level accumulation achieves a maximum absolute error of **`8.792e-07`** against the reference CUDA kernel math (`deformable_aggregation_cuda.cu`).
- **Static ONNX Export (`opset=17`, `223.9 MB`) vs. PyTorch FP32 (ONNX Runtime CPU):**
  - Selected trajectory max abs diff: **`0.0`**
  - Composite EPDMS score max abs diff: **`2.38e-05`**
  - Top-1 trajectory agreement: **`True`**

---

## 3. RTX 5090 Inference Latency & Multi-Sample Precision Parity

### Stage Breakdown (PyTorch Eager FP32)
- `ResNet-34 + FPN` visual backbone: **`6.12 ms`** (`2.9%`)
- Pure-PyTorch `FactorizedDecoder` (`grid_sample` + multi-head attention): **`206.07 ms`** (`97.1%`)

Because the eager PyTorch decoder is dominated by small-op kernel launch and memory traffic rather than dense GEMM compute, PyTorch AMP FP16 provides negligible speedup (`209.64 ms`). TensorRT graph fusion eliminates this bottleneck and delivers an order-of-magnitude speedup.

### Runtime & 20-Sample Parity Comparison

| Backend | Precision | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput | Speedup vs. PT FP32 | Engine Size | NaN Count (20 runs) | Top-1 Exact Match | Mean L2 Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 212.01 | 211.56 | 217.48 | 219.81 | 4.72 Hz | 1.00× | — | 0 | Baseline | 0.0000 m |
| PyTorch AMP | FP16 | 209.64 | 209.38 | 214.47 | 215.95 | 4.77 Hz | 1.01× | — | 0 | 15/20 (75%) | 0.0514 m |
| TensorRT 10.16 | FP32 | 27.55 | 27.37 | 28.76 | 29.55 | 36.30 Hz | 7.70× | 248.0 MB | 0 | 17/20 (85%) | 0.0485 m |
| **TensorRT 10.16** | **FP16 (Pure)** | **19.87** | **19.50** | **21.65** | **22.23** | **50.32 Hz** | **10.67×** | **116.1 MB** | **0** | **15/20 (75%)** | **0.0068 m** |
| TensorRT 10.16 | FP16 (Mixed FP32-guarded) | 22.48 | 22.15 | 24.56 | 25.03 | 44.48 Hz | 9.43× | 116.6 MB | 0 | 14/20 (70%) | 0.0552 m |

> **Note on Top-1 Index Match vs. Physical L2 Drift:** In a dense `1024 × 256` vocabulary pruned to 200 fine candidates, neighboring candidate trajectories are separated by only millimeters and frequently have near-tied scores under synthetic inputs. Small TF32/FP16 accumulation differences can switch the selected index between two virtually identical trajectories while keeping physical mean L2 drift at **`6.8 mm` (`0.0068 m`)** for TensorRT FP16.

---

## 4. Engineering Case Study: Eliminating TensorRT FP16 `NaN` Overflow

During initial TensorRT FP16 engine bring-up on Blackwell (`sm_120`), naive FP16 conversion produced **100% `NaN`** outputs across all 200 trajectory scores (`1600/1600` metric logits `NaN`), whereas PyTorch AMP FP16 produced `0 NaN`.

- **Root Cause (verified via 13-layer intermediate TensorRT output probes):**
  1. `DeformableFeatureAggregation.project_points()` clamped behind-camera depths (`depth <= 0`) to `1e-5` before dividing `u / depth`.
  2. Under FP16, `1 / 1e-5 = 100,000` exceeds the FP16 finite maximum (`65,504`), overflowing to `±Inf`.
  3. While PyTorch `F.grid_sample` silently zeros out `±Inf` coordinates, TensorRT's fused `GridSample` emits `NaN` on `±Inf` inputs. Subsequent multiplication by `valid_mask = 0` yields `NaN * 0 = NaN`, which propagates through `sum(dim=2)` into every path and trajectory score.
- **Fix (`src/trajforge/models/decoder.py` & `src/trajforge/ops/deformable_sampling.py`):**
  1. Replace `clamp(depth, min=1e-5)` with `torch.where(depth > 1e-4, depth, 1.0)` as a safe denominator.
  2. Sanitize out-of-bounds/behind-camera projected coordinates to in-bounds finite values (`0.5`) before calling `F.grid_sample`, then apply the strict `(0, 1)` open-interval validity mask afterward.
  3. Replace `float("-inf")` attention outlier fill with `-1e4` so constant folding never trips FP16 range clipping.
- **Result:** Eliminated all `NaN`s (`0/20` samples) and all TensorRT `+/-65504` constant-clipping warnings while achieving **`19.87 ms` (`50.32 Hz`)** and **`6.8 mm`** mean L2 drift.

---

## 5. Closed-Loop Latency-in-the-Loop (LitL) Verification

Injecting the measured RTX 5090 latencies directly into the deterministic 2D cut-in benchmark (`KinematicCutInEnv(obs_init_x=12.5)`, `ego_init_speed=12.0 m/s`, `collision_radius=2.4 m`, `control_dt=0.05 s`) with `SafetyGuard` enabled:

| Runtime Profile | Injected Latency | Collided | Collision Time | Min Clearance | Plans Committed (2.4 s) | Mean Plan Age | Peak Jerk |
|---|---:|:---:|---:|---:|---:|---:|---:|
| PyTorch FP32 (measured) | 212.01 ms | **Yes** | 1.50 s | 2.11 m | 6 | 308.3 ms | 260.0 m/s³ |
| TensorRT FP32 (measured) | 27.55 ms | **No** | — | **3.12 m** | 48 | 49.0 ms | 130.0 m/s³ |
| **TensorRT FP16 (measured)** | **19.87 ms** | **No** | — | **3.12 m** | **48** | **49.0 ms** | **130.0 m/s³** |

Reducing inference latency from `212.01 ms` to `19.87 ms` cuts average plan age by **84.1%** (`308.3 ms -> 49.0 ms`), halves peak braking jerk, increases minimum obstacle clearance by **+1.01 m**, and turns a rear-end cut-in collision into a safe stop.

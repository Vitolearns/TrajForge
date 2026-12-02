<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="TrajForge" src="assets/logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">
TensorRT runtime and dynamic safety gate for end-to-end driving planners
</h3>

<p align="center">
  <a href="#architecture">Architecture</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#getting-started">Getting Started</a> |
  <a href="docs/validation.md">Validation Report</a> |
  <a href="README.zh-CN.md">中文</a>
</p>

<p align="center">
  <img src="assets/navsim_realtime_replay.gif" alt="Real-world NAVSIM v2 receding-horizon replay" width="100%">
</p>

<p align="center">
  <i>Real-world NAVSIM v2 receding-horizon replay (TensorRT 10.16 FP16 + Dynamic SafetyGuard across Boston, Pittsburgh, and Singapore).</i>
</p>

## About

TrajForge is a standalone PyTorch, ONNX, and TensorRT 10 inference engine for factorized end-to-end driving planners, paired with a receding-horizon dynamic safety gate. It loads public **SparseDriveV2** (ECCV 2026) checkpoints with `strict=True` and removes dependencies on `nuplan-devkit`, `mmcv`, `pytorch-lightning`, and legacy `THC` CUDA extensions.

What it includes:

- **Pure-PyTorch deformable sampling**: replaces the custom CUDA aggregation op with ONNX-native `F.grid_sample` (`8.79e-07` max diff vs. CUDA reference) and level-wise feature accumulation.
- **TensorRT 10.16 FP16 & INT8-Mixed**: runs at `19.02 ms` (`52.6 Hz`, `11.0×` over PyTorch FP32) on RTX 5090 with `0 NaN` after fixing behind-camera FP16 `GridSample` overflow; includes a PyTorch-backed INT8 entropy calibrator with sensitivity fallback (`89.3 MB`, `0.646 m` ADE).
- **Dynamic `SafetyGuard`**: filters 200 fine candidates using EPDMS risk floors, physical lateral-accel/jerk limits, and receding-horizon constant-velocity 3D OBB clearance (`0–2 s` hard sub-step check + `2–4 s` soft penalty, `2.7 ms` CPU).
- **Latency-in-the-loop cut-in harness**: injects measured inference delay and frame drops into closed-loop stepping to quantify how lower latency prevents collisions.

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="TrajForge Pipeline" width="100%">
</p>

## Benchmarks

Measured on an RTX 5090 Laptop GPU (24 GB, `sm_120`), PyTorch `2.11.0+cu128`, TensorRT `10.16.1.11`, batch size `1`, using `sparsedrive_navsimv2_90p3.ckpt` (`50.88M` params) on **70 independent real NAVSIM v2 scenes** across Boston, Pittsburgh, and Singapore (32 separate scenes used for INT8 calibration). See [docs/validation.md](docs/validation.md) for the full report, including the FP16 `GridSample NaN` root-cause analysis and OpenScene vanished-track sanitization.

<p align="center">
  <img src="assets/benchmark_overview.png" alt="RTX 5090 latency and SafetyGuard ablation" width="100%">
</p>

| Backend | Precision | Mean (ms) | P95 (ms) | Throughput | Engine | NaN | Top-1 Match | GT ADE@2s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.8 Hz | — | 0 | 100.0% | 0.636 m |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.8 Hz | 248.0 MB | 0 | 100.0% | 0.636 m |
| **TensorRT 10.16** | **FP16** | **19.02** | **19.24** | **52.6 Hz** | **116.1 MB** | **0** | **82.9%** | **0.645 m** |
| TensorRT 10.16 | INT8 Pure | 35.29 | 35.86 | 28.3 Hz | 178.1 MB | 0 | 0.0% | 0.964 m |
| **TensorRT 10.16** | **INT8 Mixed** | **22.02** | **22.48** | **45.4 Hz** | **89.3 MB** | **0** | **10.0%** | **0.646 m** |

`SafetyGuard` ablation over TensorRT FP16 candidates (70 scenes):

| Policy | GT ADE@2s | Real Dyn Coll. (2s) | CV Coll. (4s) | Kin. Viol. | Peak Jerk | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| Raw Argmax | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% |
| Kin + Risk | 0.634 m | 1.4% | 15.7% | 0.0% | 2.52 m/s³ | 0.0% |
| Static 3D Box (4s) | 0.998 m | 0.0% | 5.7% | 0.0% | 2.86 m/s³ | 11.4% |
| Dynamic CV (4s Hard) | 0.905 m | 0.0% | 2.9% | 0.0% | 2.74 m/s³ | 8.6% |
| **Receding-Horizon CV (2s Hard + 4s Soft)** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | **0.0%** |

In the closed-loop cut-in benchmark (`obs_init_x=12.5 m`, `v_ego=12 m/s`), injecting measured PyTorch latency (`212.0 ms`) leads to a collision at `1.50 s`, while measured TensorRT FP16 latency (`19.9 ms`) brakes to a safe stop with `3.12 m` clearance.

<p align="center">
  <img src="assets/litl_cutin_comparison.gif" alt="Closed-loop latency-in-the-loop cut-in comparison" width="100%">
</p>

<p align="center">
  <i>Latency-in-the-loop cut-in rollout: PyTorch FP32 (212 ms, collision at 1.50 s) vs. TensorRT FP16 (19.9 ms, safe stop with 3.12 m clearance).</i>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/real_scene_safety_override.png" alt="SafetyGuard override" width="100%">
      <i>Multi-precision trajectories vs. human GT &amp; SafetyGuard override</i>
    </td>
    <td align="center" width="50%">
      <img src="assets/real_scene_dense_traffic.png" alt="Dense traffic" width="100%">
      <i>Dense urban traffic interaction</i>
    </td>
  </tr>
</table>

## Getting Started

Install and run the CPU test suite (no checkpoints or GPU required):

```bash
pip install -e ".[dev]"
pytest
```

Using `SafetyGuard` on planner outputs:

```python
from trajforge import DynamicObstacle, SafetyConfig, SafetyGuard

guard = SafetyGuard(SafetyConfig())
obstacles = [
    DynamicObstacle(cx=14.0, cy=0.0, length=4.6, width=2.0, yaw=0.0, vx=9.5, vy=0.0),
]
verdict = guard.select(
    candidate_trajectories,  # [200, 8, 3]
    metric_logits,           # [8, 200]
    ego_speed=10.0,
    dynamic_obstacles=obstacles,
)
traj = verdict.trajectory
```

Reproducing TensorRT benchmarks and real NAVSIM v2 evaluation on GPU:

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150
python scripts/plot_benchmarks.py
python scripts/render_demos.py
```

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for upstream attributions (SparseDriveV2, NAVSIM, Bench2Drive).

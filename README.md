<p align="center">
  <img src="assets/hero_banner.svg" alt="TrajForge — TensorRT-Accelerated, Safety-Guarded End-to-End Driving Planner" width="100%"/>
</p>

<p align="center">
  <a href="docs/validation.md"><img src="assets/badges.svg" alt="CI 15 pytest passed · Python 3.10+ · PyTorch 2.11 cu128 · TensorRT 10.16 · ONNX Opset 17 · Apache 2.0" width="820"/></a>
</p>

<p align="center">
  <a href="#visual-replay">Visual Replay</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#engineering-notes">Engineering Notes</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/validation.md">Validation Report</a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  Standalone PyTorch / ONNX / TensorRT 10 runtime and receding-horizon dynamic safety gate for factorized end-to-end driving planners — compatible with public <strong>SparseDriveV2</strong> (ECCV 2026) checkpoints with zero <code>nuplan-devkit</code>, <code>mmcv</code>, or legacy custom CUDA ops.
</p>

---

## Visual Replay

Synchronized real-world NAVSIM v2 camera feeds (`CAM_L0 | CAM_F0 | CAM_R0`), BEV 200-candidate EPDMS score heatmap, 3D obstacle boxes with 1.0 s velocity vectors, PyTorch FP32 / TensorRT FP16 / INT8-Mixed trajectories vs. human expert GT, and 8-head compliance diagnostics:

<p align="center">
  <img src="assets/real_scene_safety_override.png" alt="TrajForge Real-World SafetyGuard Override Replay" width="100%"/>
</p>

<details>
<summary><strong>More real-world driving scenes</strong> (Urban Multi-Agent Cruise · Dense Traffic Interaction)</summary>
<br/>
<p align="center">
  <img src="assets/real_scene_urban_cruise.png" alt="Urban Multi-Agent Cruise" width="100%"/>
</p>
<p align="center">
  <img src="assets/real_scene_dense_traffic.png" alt="Dense Traffic Interaction" width="100%"/>
</p>
</details>

## Highlights

| Subsystem | Engineering Implementation | Verified Result |
|---|---|---|
| **Zero-Custom-Op Core** | Rewrites multi-view deformable aggregation with ONNX-native `F.grid_sample` + level-wise accumulation; drops `mmcv` & `THC/THCAtomics.cuh` | `8.79e-07` max abs diff vs. CUDA kernel; `strict=True` weight parity (`50.88M`) |
| **TensorRT 10.16 Runtime** | FP16-safe camera projection (`0 NaN` on Blackwell `sm_120`) + zero-`pycuda` INT8 entropy calibrator with sensitivity-aware fallback | **`19.02 ms` (`52.56 Hz`, `11.02×`)** FP16; **`89.3 MB`** INT8-Mixed (`0.646 m` ADE) |
| **Dynamic `SafetyGuard`** | Receding-horizon CV 3D OBB check (`0–2 s` hard sub-step gate + `2–4 s` soft margin), EPDMS floors, kinematic limits & braking fallback | **`0.0%`** real dyn collisions, **`0.0%`** fallbacks, **`0.632 m`** ADE (`2.73 ms` CPU) |
| **Latency-in-the-Loop** | Asynchronous inference delay & frame-drop simulator (`LatencyClosedLoopWrapper`) for closed-loop cut-in safety regression | `212.0 ms` PyTorch collision (`1.50 s`) → `19.9 ms` TensorRT safe stop (`3.12 m`) |

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="TrajForge End-to-End Inference and Safety Architecture" width="100%"/>
</p>

## Benchmarks

Measured on **NVIDIA GeForce RTX 5090 Laptop GPU (24 GB, Blackwell `sm_120`)**, Ubuntu 24.04 (WSL2), `PyTorch 2.11.0+cu128`, `TensorRT 10.16.1.11`, static `B=1` with official `sparsedrive_navsimv2_90p3.ckpt` (`50.88M` params) across **70 independent real-world NAVSIM v2 scenes** (Boston, Pittsburgh, Singapore; 32 held-out scenes for INT8 calibration). Full methodology and raw JSON dumps are in [`docs/validation.md`](docs/validation.md).

<p align="center">
  <img src="assets/benchmark_overview.png" alt="TrajForge RTX 5090 Multi-Precision and SafetyGuard Benchmarks" width="100%"/>
</p>

### 1. Multi-Precision Runtime & Real-Road Accuracy (70 Scenes)

| Backend | Precision | Mean (ms) | P95 (ms) | Throughput | Speedup | Engine | NaN | Top-1 Match | GT ADE@2s | Pred EPDMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.77 Hz | 1.00× | — | 0 | 100.0% | 0.636 m | 12.847 |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.78 Hz | 7.92× | 248.0 MB | 0 | 100.0% | 0.636 m | 12.848 |
| **TensorRT 10.16** | **FP16 (Default)** | **19.02** | **19.24** | **52.56 Hz** | **11.02×** | **116.1 MB** | **0** | **82.9%** | **0.645 m** | **12.848** |
| TensorRT 10.16 | INT8 Pure (Full PTQ) | 35.29 | 35.86 | 28.33 Hz | 5.94× | 178.1 MB | 0 | 0.0% | 0.964 m | 7.978 |
| **TensorRT 10.16** | **INT8 Mixed (Fallback)** | **22.02** | **22.48** | **45.41 Hz** | **9.52×** | **89.3 MB** | **0** | **10.0%** | **0.646 m** | **12.856** |

### 2. `SafetyGuard` Real-Road Ablation (TensorRT FP16, 70 Scenes)

| Policy | GT ADE@2s | Real Dyn GT Coll. (2s) | CV Coll. (4s) | Kin. Violations | Peak Jerk | Override | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Raw Argmax` | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% | 0.0% |
| `SafetyGuard (Kin + Risk)` | 0.634 m | 1.4% | 15.7% | **0.0%** | 2.52 m/s³ | 10.0% | **0.0%** |
| `SafetyGuard (Static 3D Box, 4s)` | 0.998 m | **0.0%** | 5.7% | **0.0%** | 2.86 m/s³ | 27.1% | 11.4% |
| `SafetyGuard (Dynamic CV, 4s Hard)` | 0.905 m | **0.0%** | **2.9%** | **0.0%** | 2.74 m/s³ | 28.6% | 8.6% |
| **`SafetyGuard (Receding-Horizon CV)`** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | 24.3% | **0.0%** |

### 3. Closed-Loop Latency-in-the-Loop Cut-In (`obs_init_x=12.5 m`, `v_ego=12 m/s`)

| Runtime Profile | Injected Latency | Outcome | Min Clearance | Plans / 2.4 s | Mean Plan Age | Peak Jerk |
|---|---:|:---:|---:|---:|---:|---:|
| PyTorch FP32 (measured) | 212.01 ms | Collision (`1.50 s`) | 2.11 m | 6 | 308.3 ms | 260.0 m/s³ |
| **TensorRT FP16 (measured)** | **19.87 ms** | **Safe Stop** | **3.12 m** | **48** | **49.0 ms** | **130.0 m/s³** |

## Engineering Notes

<details>
<summary><strong>1. Eliminating TensorRT FP16 <code>GridSample NaN</code> Overflow</strong></summary>
<br/>
Naive FP16 conversion produced <code>100% NaN</code> across all 200 trajectory scores while PyTorch AMP remained finite. 13-layer intermediate TensorRT probes traced the root cause to behind-camera depth clamping (<code>clamp(depth, min=1e-5)</code> → <code>u / 1e-5 &gt; 65,504</code> → <code>±Inf</code>): TensorRT's fused <code>GridSample</code> emits <code>NaN</code> on <code>±Inf</code> coordinates, and masking afterward computes <code>NaN * 0 = NaN</code>. Replacing the denominator with <code>torch.where(depth &gt; 1e-4, depth, 1.0)</code> and sanitizing out-of-bounds coordinates before <code>F.grid_sample</code> eliminates all <code>NaN</code>s (<code>0/70</code> real scenes) and all FP16 constant-clipping warnings.
</details>

<details>
<summary><strong>2. Why Full-Graph INT8 Is Slower Than FP16 — and How Sensitivity Fallback Fixes It</strong></summary>
<br/>
Stage profiling shows <code>97.1%</code> of eager latency lives in the non-convolutional <code>FactorizedDecoder</code> (3D→2D projection, <code>GridSample</code>, attention, LayerNorm). Full-graph INT8 PTQ inserts heavy Q/DQ format conversions (slowing inference to <code>35.29 ms</code> and growing the engine to <code>178.1 MB</code>) while collapsing candidate ranking (<code>ADE@2s = 0.964 m</code>). Restricting INT8 to the <code>ResNet-34 + FPN</code> encoder while pinning decoder geometry to FP16 and the 8 EPDMS <code>metric_heads</code> to FP32 shrinks the engine to <strong><code>89.3 MB</code></strong> (<code>-64%</code> vs. FP32) and restores <strong><code>ADE@2s = 0.646 m</code></strong> at <code>22.02 ms</code>.
</details>

<details>
<summary><strong>3. Receding-Horizon Dynamic CV Avoidance &amp; Vanished-Track Sanitization</strong></summary>
<br/>
Freezing lead vehicles as static boxes over 4 s induces <code>11.4%</code> false braking; enforcing a hard linear CV gate over 4 s still causes <code>8.6%</code> fallbacks due to trajectory divergence beyond 2 s. Splitting clearance into a <strong>2.0 s hard sub-step OBB gate</strong> (0.25 s step) plus a <strong>2.0–4.0 s soft clearance penalty</strong> hits <code>0.0%</code> real dynamic GT collisions, <code>0.0%</code> fallbacks, and <code>0.632 m</code> ADE@2s in <code>2.73 ms</code> CPU. Auditing real OpenScene/NAVSIM logs also uncovered <code>542/12,521</code> degenerate <code>(0, 0)</code> vanished-track placeholders and <code>134</code> finite-difference velocity spikes (<code>34–163 m/s</code>); <code>sanitize_box_annotations()</code> and defensive speed clamping inside <code>SafetyGuard</code> bring human GT dynamic collisions to <code>0/70</code>.
</details>

## Quick Start

### CPU Installation & Verification (Zero Weights / Zero GPU)

```bash
pip install -e ".[dev]"
pytest
```

### Minimal `SafetyGuard` Usage

```python
from trajforge import DynamicObstacle, SafetyConfig, SafetyGuard

guard = SafetyGuard(SafetyConfig())
obstacles = [
    DynamicObstacle(cx=14.0, cy=0.0, length=4.6, width=2.0, yaw=0.0, vx=9.5, vy=0.0),
]
verdict = guard.select(
    candidate_trajectories,  # [200, 8, 3] ego-frame poses from TensorRT / PyTorch
    metric_logits,           # [8, 200] EPDMS sub-metric logits
    ego_speed=10.0,
    dynamic_obstacles=obstacles,
)
selected_traj = verdict.trajectory  # [8, 3] verified trajectory (or min-risk brake fallback)
```

### GPU TensorRT & Real NAVSIM v2 Reproduction

```bash
# 1. Download public SparseDriveV2 NAVSIM v2 checkpoint & k-means anchors
python scripts/prepare_assets.py

# 2. Export static ONNX, build TensorRT FP32/FP16 engines, and run LitL cut-in benchmark
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20

# 3. Run 70-scene real NAVSIM v2 multi-precision (FP32/FP16/INT8) + SafetyGuard ablation
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150

# 4. Regenerate benchmark summary chart
python scripts/plot_benchmarks.py
```

## Repository Layout

```text
TrajForge/
├── assets/                     # Vector banner, badges, architecture SVG, replay & benchmark figures
├── docs/validation.md          # Complete hardware protocol, quantization & ablation report
├── results/                    # Reproducible JSON benchmark archives
├── scripts/
│   ├── prepare_assets.py       # Public SparseDriveV2 checkpoint & anchor fetcher
│   ├── benchmark_runtime.py    # ONNX export, TensorRT FP32/FP16 parity & LitL cut-in suite
│   ├── eval_navsim_real.py     # 70-scene real NAVSIM v2 INT8/FP16 & SafetyGuard evaluator
│   └── plot_benchmarks.py      # Generates assets/benchmark_overview.png from JSON results
├── src/trajforge/
│   ├── ops/                    # ONNX-native deformable multi-view sampling (zero custom CUDA)
│   ├── models/                 # MultiViewBackbone, FactorizedDecoder & strict checkpoint loader
│   ├── deploy/                 # Static ONNX exporter, zero-pycuda INT8 calibrator & TRT 10 runner
│   ├── safety/                 # Receding-horizon dynamic CV SafetyGuard
│   ├── data/                   # Standalone NAVSIM v2 loader, box sanitizer & collision evaluators
│   └── sim/                    # Asynchronous Latency-in-the-Loop closed-loop harness
└── tests/                      # 15 CPU-runnable unit & operator parity tests (GitHub Actions CI)
```

## License & Attribution

Released under the [Apache License 2.0](LICENSE). Built as a clean-room deployment and safety extension compatible with public **SparseDriveV2** (ECCV 2026) weights and evaluated on **NAVSIM v2**; see [NOTICE.md](NOTICE.md) for upstream attributions.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="TrajForge" src="assets/logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">
面向端到端驾驶规划器的 TensorRT 推理运行时与动态安全门控
</h3>

<p align="center">
  <a href="#架构">架构</a> |
  <a href="#实测结果">实测结果</a> |
  <a href="#快速开始">快速开始</a> |
  <a href="docs/validation.md">完整验证报告</a> |
  <a href="README.md">English</a>
</p>

<p align="center">
  <img src="assets/navsim_realtime_replay.gif" alt="NAVSIM v2 真实道路滚动时域回放" width="100%">
</p>

<p align="center">
  <i>NAVSIM v2 真实道路滚动时域回放（TensorRT 10.16 FP16 + 动态 SafetyGuard，波士顿 / 匹兹堡 / 新加坡）。</i>
</p>

## 简介

TrajForge 是一个面向因式分解打分式端到端规划器的独立 PyTorch / ONNX / TensorRT 10 推理引擎，配套滚动时域动态安全门控。项目可直接以 `strict=True` 加载公开的 **SparseDriveV2**（ECCV 2026）权重，不依赖 `nuplan-devkit`、`mmcv`、`pytorch-lightning` 或旧版 `THC` 自定义 CUDA 算子。

主要内容：

- **纯 PyTorch 可变形采样**：用 ONNX 原生 `F.grid_sample` 与逐层累加替代原版自定义 CUDA 算子，与参考核最大误差 `8.79e-07`。
- **TensorRT 10.16 FP16 与 INT8-Mixed**：修复相机后方点透视除法导致的 FP16 `GridSample NaN` 后，RTX 5090 实测 `19.02 ms`（`52.6 Hz`，较 PyTorch 提速 `11.0×`、`0 NaN`）；配套基于 PyTorch 张量的无 `pycuda` INT8 熵校准与敏感层回退（`89.3 MB`，`0.646 m` ADE）。
- **动态 `SafetyGuard`**：对 200 条细粒度候选施加 EPDMS 风险底线、侧向加速度/Jerk 物理约束，以及滚动时域恒速外推 3D OBB 碰撞检测（`0–2 s` 子步硬约束 + `2–4 s` 软清距惩罚，单帧 CPU `2.7 ms`）。
- **时延在环急切入评测**：将实测推理耗时与掉帧注入异步闭环仿真，直接验证推理提速对防碰撞的影响。

## 架构

<p align="center">
  <img src="assets/architecture.svg" alt="TrajForge 推理与安全架构" width="100%">
</p>

## 实测结果

实测平台：RTX 5090 Laptop GPU (24 GB, `sm_120`)，PyTorch `2.11.0+cu128`，TensorRT `10.16.1.11`，`B=1`，权重为 `sparsedrive_navsimv2_90p3.ckpt`（`50.88M` 参数），评测集为波士顿 / 匹兹堡 / 新加坡三城 **70 个独立真实 NAVSIM v2 场景**（另 32 个独立场景用于 INT8 校准）。完整报告、FP16 `NaN` 排障与 OpenScene 消失框清洗分析见 [docs/validation.md](docs/validation.md)。

<p align="center">
  <img src="assets/benchmark_overview.png" alt="RTX 5090 多精度延迟与 SafetyGuard 消融" width="100%">
</p>

| 后端 | 精度 | Mean (ms) | P95 (ms) | 吞吐 | 引擎体积 | NaN | Top-1 一致 | GT ADE@2s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.8 Hz | — | 0 | 100.0% | 0.636 m |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.8 Hz | 248.0 MB | 0 | 100.0% | 0.636 m |
| **TensorRT 10.16** | **FP16** | **19.02** | **19.24** | **52.6 Hz** | **116.1 MB** | **0** | **82.9%** | **0.645 m** |
| TensorRT 10.16 | INT8 Pure | 35.29 | 35.86 | 28.3 Hz | 178.1 MB | 0 | 0.0% | 0.964 m |
| **TensorRT 10.16** | **INT8 Mixed** | **22.02** | **22.48** | **45.4 Hz** | **89.3 MB** | **0** | **10.0%** | **0.646 m** |

TensorRT FP16 候选轨迹上的 `SafetyGuard` 消融（70 场景）：

| 策略 | GT ADE@2s | 真实动态碰撞 (2s) | CV 碰撞 (4s) | 运动学越界 | 峰值 Jerk | 兜底急刹 |
|---|---:|---:|---:|---:|---:|---:|
| Raw Argmax | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% |
| Kin + Risk | 0.634 m | 1.4% | 15.7% | 0.0% | 2.52 m/s³ | 0.0% |
| 静态 3D 框 (4s) | 0.998 m | 0.0% | 5.7% | 0.0% | 2.86 m/s³ | 11.4% |
| 动态 CV 硬门控 (4s) | 0.905 m | 0.0% | 2.9% | 0.0% | 2.74 m/s³ | 8.6% |
| **滚动时域动态 CV (2s 硬 + 4s 软)** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | **0.0%** |

在急切入时延闭环测试中（`obs_init_x=12.5 m`，`v_ego=12 m/s`），注入实测 PyTorch 耗时（`212.0 ms`）会在 `1.50 s` 发生碰撞，而注入 TensorRT FP16 耗时（`19.9 ms`）能够以 `3.12 m` 安全间距刹停。

<p align="center">
  <img src="assets/litl_cutin_comparison.gif" alt="时延在环急切入左右分屏对比" width="100%">
</p>

<p align="center">
  <i>时延在环急切入闭环对比：PyTorch FP32（212 ms，1.50 s 碰撞）vs. TensorRT FP16（19.9 ms，3.12 m 安全刹停）。</i>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/real_scene_safety_override.png" alt="多精度轨迹与 SafetyGuard 接管" width="100%">
      <i>多精度轨迹与人类真值对比及 SafetyGuard 接管</i>
    </td>
    <td align="center" width="50%">
      <img src="assets/real_scene_dense_traffic.png" alt="密集交通交互" width="100%">
      <i>密集交通交互</i>
    </td>
  </tr>
</table>

## 快速开始

安装并运行 CPU 单元测试（无需权重和 GPU）：

```bash
pip install -e ".[dev]"
pytest
```

调用 `SafetyGuard` 过滤候选轨迹：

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

在 GPU 上复现 TensorRT 编译与 70 场景 NAVSIM v2 评测：

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150
python scripts/plot_benchmarks.py
python scripts/render_demos.py
```

## 协议

Apache 2.0，上游项目引用详见 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)（SparseDriveV2、NAVSIM、Bench2Drive）。

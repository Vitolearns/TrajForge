# TrajForge

**面向车端部署的 TensorRT 加速、显式安全兜底端到端驾驶规划器——基于 70 个真实 NAVSIM v2 道路场景与闭环时延验证。**

[真实道路回放](#真实道路回放) · [项目定位](#项目定位) · [真实场景实测](#70-个真实-navsim-v2-场景实测数据) · [快速开始](#快速开始) · [完整验证报告](docs/validation.md) · [English](README.md)

---

## 真实道路回放

三路真实前视相机拼接（`CAM_L0 | CAM_F0 | CAM_R0`）+ BEV 200 候选轨迹热力图 + 真实 3D 障碍物框 + PyTorch FP32 / TensorRT FP16 / INT8-Mixed 与人类专家轨迹对比 + `SafetyGuard` 8 项 EPDMS 指标诊断：

![TrajForge 真实道路回放](assets/real_scene_safety_override.png)

<details>
<summary>展开查看更多真实道路场景（城市多车巡航 / 密集交通交互）</summary>

![城市多车巡航](assets/real_scene_urban_cruise.png)
![密集交通交互](assets/real_scene_dense_traffic.png)

</details>

---

## 项目定位

以 **SparseDriveV2**（ECCV 2026）为代表的因式分解打分式端到端规划器，仅用 50.9M 参数量的 ResNet-34 骨干即可在 `1024 × 256` 稠密轨迹词表上取得领先性能。但科研代码库普遍耦合重型训练框架（`nuplan-devkit`、`mmcv`、`pytorch-lightning`）、依赖在现代 CUDA 12.8+ / Blackwell 显卡上无法编译或导出 TensorRT 的旧版自定义 CUDA 算子（`THC/THCAtomics.cuh`），且缺少显式运动学安全门控与真实推理时延闭环评测。

TrajForge 面向工程落地重构了这一技术路线：

- **零自定义算子纯 PyTorch 底座：** 用 ONNX 原生 `F.grid_sample` 与逐层累加重写多视角多尺度可变形特征聚合，与原版 CUDA 核最大误差 **`8.79e-07`**，支持官方 `SparseDriveV2` 权重 `strict=True`（`0 missing / 0 unexpected`）严格加载。
- **FP16 数值安全 & INT8 敏感层混合精度 TensorRT 10.16 引擎：** 定位并根治相机后方点透视除法溢出导致 TensorRT `GridSample` 输出 `NaN` 的问题，在 70 个真实道路场景上实现 **`19.02 ms`（`52.56 Hz`，`11.02×` 加速）**、**`0 NaN`**、ADE@2s 仅差 `9 mm`；进一步实现零 `pycuda` 的真实路采 INT8 熵校准器与敏感层回退，将全网 INT8 的精度崩塌（`0.964 m`）恢复至 **`0.646 m`**，且引擎体积压缩至全组最小 **`89.3 MB`**。
- **滚动时域动态安全门控（`SafetyGuard`）：** 在 8 项 EPDMS 风险底线与物理运动学约束之外，实现基于恒速外推（CV）的子步时空 3D OBB 碰撞检测（近程 2.0 s 硬约束 + 远程 2.0–4.0 s 软清距惩罚，单帧 CPU 耗时 `2.73 ms`）。在 70 个真实场景中同时实现 **`0.0%` 真实未来动态碰撞**、**`0.0%` 运动学越界**、**`0.0%` 误触发急刹**、峰值 Jerk 降低 **`13.2%`**（`2.81 -> 2.44 m/s³`），人类轨迹 ADE@2s 提升至全组最优 **`0.632 m`**。
- **时延在环闭环验证（`LatencyClosedLoopWrapper`）：** 将实测推理耗时注入 2D 急切入闭环，直接量化从 `212.0 ms`（1.50 s 碰撞）压至 `19.9 ms`（3.12 m 安全刹停）对闭环防碰撞的真实收益。

## 70 个真实 NAVSIM v2 场景实测数据

测试环境：**NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)** · WSL2 Ubuntu 24.04 · `PyTorch 2.11.0+cu128` · `TensorRT 10.16.1.11`，`B=1`（`50.88M` 参数，官方 `sparsedrive_navsimv2_90p3.ckpt`）。数据源自 NAVSIM v2.2 `warmup_two_stage`（波士顿 / 匹兹堡 / 新加坡三城共 102 个真实场景，严格划分为 **32 场景 INT8 校准集 + 70 场景独立评估集**）。完整分析与 FP16/INT8 排障复盘见 [docs/validation.md](docs/validation.md)。

### 多精度推理耗时与真实道路规划精度

| 推理后端 | 精度策略 | Mean (ms) | P95 (ms) | 吞吐 | 加速比 | 引擎体积 | NaN (70 场景) | Top-1 一致 | 人类 GT ADE@2s | 预测 EPDMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.77 Hz | 1.00× | — | 0 | 100.0% | 0.636 m | 12.847 |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.78 Hz | 7.92× | 248.0 MB | 0 | 100.0% | 0.636 m | 12.848 |
| **TensorRT 10.16** | **FP16（推荐）** | **19.02** | **19.24** | **52.56 Hz** | **11.02×** | **116.1 MB** | **0** | **82.9%** | **0.645 m** | **12.848** |
| TensorRT 10.16 | INT8 Pure（全网 PTQ） | 35.29 | 35.86 | 28.33 Hz | 5.94× | 178.1 MB | 0 | 0.0% | 0.964 m | 7.978 |
| **TensorRT 10.16** | **INT8 Mixed（敏感层回退）** | **22.02** | **22.48** | **45.41 Hz** | **9.52×** | **89.3 MB** | **0** | **10.0%** | **0.646 m** | **12.856** |

### 真实道路 `SafetyGuard` 消融实验（70 场景，TensorRT FP16）

| 决策策略 | 人类 GT ADE@2s | 真实未来动态碰撞 (2s) | CV 动态碰撞 (4s) | 运动学越界率 | 平均峰值 Jerk | Top-1 改选率 | 紧急制动兜底率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Raw Argmax`（无门控） | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% | 0.0% |
| `SafetyGuard (Kin + Risk)` | 0.634 m | 1.4% | 15.7% | **0.0%** | 2.52 m/s³ | 10.0% | **0.0%** |
| `SafetyGuard (静态 3D 框, 4s)` | 0.998 m | **0.0%** | 5.7% | **0.0%** | 2.86 m/s³ | 27.1% | 11.4% |
| `SafetyGuard (动态 CV 硬门控, 4s)` | 0.905 m | **0.0%** | **2.9%** | **0.0%** | 2.74 m/s³ | 28.6% | 8.6% |
| **`SafetyGuard (滚动时域动态 CV, 2s 硬 + 4s 软)`** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | 24.3% | **0.0%** |

## 快速开始

无需下载权重或配置 GPU，可直接运行 CPU 单元测试（15 项）：

```bash
cd trajforge
pytest
```

在 GPU 环境下拉取官方权重并复现 ONNX / TensorRT FP32/FP16/INT8 与真实 NAVSIM v2 评测：

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150
```

## 当前进度

- **M0（已完成）：** 独立核心架构、ONNX 原生可变形采样、`SafetyGuard`、`LatencyClosedLoopWrapper`、CPU 测试套件与 CI 配置。
- **M1（已完成）：** RTX 5090 (CUDA 12.8) 环境配置、官方 `SparseDriveV2` 权重 `strict=True` 加载与数值对齐。
- **M2（已完成）：** 静态图 ONNX 导出、TensorRT 10.16 FP32/FP16 引擎编译、FP16 `NaN` 溢出根治及 LitL 时延闭环验证。
- **M3（已完成）：** 70 个真实 NAVSIM v2 场景多精度（FP32/FP16/INT8 敏感层回退）评测、`SafetyGuard` 真实消融及三相机+BEV 高清回放图。
- **M4a（已完成）：** 滚动时域恒速外推（CV）动态 3D 障碍物避障闭环（`0.0%` 真实动态碰撞、`0.0%` 误刹、`ADE@2s = 0.632 m`）与 OpenScene 消失框瞬移毛刺清洗。
- **M4b（扩展方向）：** CARLA 0.9.15 Bench2Drive 全闭环仿真接入。

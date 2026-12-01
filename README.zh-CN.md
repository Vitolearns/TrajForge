# TrajForge

**面向车端部署的 TensorRT 加速、显式安全兜底端到端驾驶规划器与闭环时延验证框架。**

[项目定位](#项目定位) · [RTX 5090 实测](#rtx-5090-实测数据) · [快速开始](#快速开始) · [验证报告](docs/validation.md) · [English](README.md)

---

## 项目定位

以 **SparseDriveV2**（ECCV 2026）为代表的因式分解打分式端到端规划器，仅用 50.9M 参数量的 ResNet-34 骨干即可在 `1024 × 256` 稠密轨迹词表上取得领先性能。但科研代码库普遍耦合重型训练框架（`nuplan-devkit`、`mmcv`、`pytorch-lightning`）、依赖在现代 CUDA 12.8+ / Blackwell 显卡上无法编译或导出 TensorRT 的旧版自定义 CUDA 算子（`THC/THCAtomics.cuh`），且缺少显式运动学安全门控与真实推理时延闭环评测。

TrajForge 面向工程落地重构了这一技术路线：

- **零自定义算子纯 PyTorch 底座：** 用 ONNX 原生 `F.grid_sample` 与逐层累加重写多视角多尺度可变形特征聚合，与原版 CUDA 核最大误差 **`8.79e-07`**，支持官方 `SparseDriveV2` 权重 `strict=True`（`0 missing / 0 unexpected`）严格加载。
- **FP16 数值安全 TensorRT 10.16 引擎：** 定位并根治相机后方点透视除法溢出导致 TensorRT `GridSample` 输出 `NaN` 的问题，在 RTX 5090 Laptop 上实现 **`19.87 ms`（`50.32 Hz`，10.67× 加速）**、20 组输入 **`0 NaN`**、平均轨迹 L2 漂移仅 **`6.8 mm`**。
- **显式安全门控（`SafetyGuard`）：** 在 8 项 EPDMS 子指标基础上叠加安全概率底线、物理运动学约束（速度/加减速/侧向加速度/加加速度）、扫掠线段避障校验、帧间迟滞防抖与全候选失效时的确定性紧急制动兜底。
- **时延在环闭环验证（`LatencyClosedLoopWrapper`）：** 将实测推理耗时与丢帧注入闭环控车步进，直接量化推理加速对高危切入场景防碰撞率的真实收益。

## RTX 5090 实测数据

测试环境：**NVIDIA GeForce RTX 5090 Laptop GPU (24 GB)** · WSL2 Ubuntu 24.04 · `PyTorch 2.11.0+cu128` · `TensorRT 10.16.1.11`，`B=1`（`50.88M` 参数，官方 `sparsedrive_navsimv2_90p3.ckpt`，30 次预热 + 150 次 CUDA Event 计时）。完整压测方法与 FP16 `NaN` 排障复盘见 [docs/validation.md](docs/validation.md)。

| 推理后端 | 精度 | Mean (ms) | P95 (ms) | 吞吐 | 加速比 | 引擎体积 | NaN (20 组) | 平均 L2 漂移 | 切入闭环验证 |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| PyTorch Eager | FP32 | 212.01 | 217.48 | 4.72 Hz | 1.00× | — | 0 | 0.0000 m | 1.50 s 碰撞（最小间距 `2.11 m`） |
| PyTorch AMP | FP16 | 209.64 | 214.47 | 4.77 Hz | 1.01× | — | 0 | 0.0514 m | — |
| TensorRT 10.16 | FP32 | 27.55 | 28.76 | 36.30 Hz | 7.70× | 248.0 MB | 0 | 0.0485 m | 安全刹停（最小间距 `3.12 m`） |
| **TensorRT 10.16** | **FP16** | **19.87** | **21.65** | **50.32 Hz** | **10.67×** | **116.1 MB** | **0** | **0.0068 m** | **安全刹停（最小间距 `3.12 m`）** |

## 快速开始

无需下载权重或配置 GPU，可直接运行 CPU 单元测试：

```bash
cd trajforge
pytest
```

在 GPU 环境下拉取官方权重并复现 ONNX / TensorRT 压测：

```bash
python scripts/prepare_assets.py
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20
```

## 当前进度

- **M0（已完成）：** 独立核心架构、ONNX 原生可变形采样、`SafetyGuard`、`LatencyClosedLoopWrapper`、CPU 测试套件与 CI 配置。
- **M1（已完成）：** RTX 5090 (CUDA 12.8) 环境配置、官方 `SparseDriveV2` 权重 `strict=True` 加载与数值对齐。
- **M2（已完成）：** 静态图 ONNX 导出、TensorRT 10.16 FP32/FP16 引擎编译、FP16 `NaN` 溢出根治及 RTX 5090 压测报告（`docs/validation.md`）。
- **M3（下一步）：** NAVSIM v2 离线回灌评测（原始 argmax vs `SafetyGuard`；FP32 vs TensorRT FP16/INT8）。
- **M4（计划中）：** CARLA 0.9.15 Bench2Drive 高冲突场景时延在环闭环评测与 BEV 可视化回放。

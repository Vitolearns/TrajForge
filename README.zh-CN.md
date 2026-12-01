<p align="center">
  <img src="assets/hero_banner.svg" alt="TrajForge — TensorRT 加速与显式安全兜底的端到端驾驶规划器" width="100%"/>
</p>

<p align="center">
  <a href="docs/validation.md"><img src="assets/badges.svg" alt="CI 15 pytest passed · Python 3.10+ · PyTorch 2.11 cu128 · TensorRT 10.16 · ONNX Opset 17 · Apache 2.0" width="820"/></a>
</p>

<p align="center">
  <a href="#真实道路回放">真实道路回放</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#实测基准">实测基准</a> ·
  <a href="#核心工程实践">核心工程实践</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/validation.md">完整验证报告</a> ·
  <a href="README.md"><strong>English</strong></a>
</p>

<p align="center">
  面向车端部署重构的端到端驾驶规划推理底座与滚动时域动态安全门控——原生兼容 <strong>SparseDriveV2</strong>（ECCV 2026）公开权重，彻底剥离 <code>nuplan-devkit</code>、<code>mmcv</code> 与旧版自定义 CUDA 算子。
</p>

---

## 真实道路回放

NAVSIM v2 真实三路相机输入（`CAM_L0 | CAM_F0 | CAM_R0`）、BEV 200 候选 EPDMS 热力图、带 1.0 s 速度矢量的真实 3D 障碍物框、PyTorch FP32 / TensorRT FP16 / INT8-Mixed 与人类专家轨迹对比，以及 8 项合规子指标诊断：

<p align="center">
  <img src="assets/real_scene_safety_override.png" alt="TrajForge 真实道路 SafetyGuard 接管回放" width="100%"/>
</p>

<details>
<summary><strong>展开查看更多真实道路场景</strong>（城市多车巡航 · 密集交通交互）</summary>
<br/>
<p align="center">
  <img src="assets/real_scene_urban_cruise.png" alt="城市多车巡航" width="100%"/>
</p>
<p align="center">
  <img src="assets/real_scene_dense_traffic.png" alt="密集交通交互" width="100%"/>
</p>
</details>

## 核心能力

| 模块 | 工程实现 | 实测指标 |
|---|---|---|
| **零自定义算子底座** | 用 ONNX 原生 `F.grid_sample` 与逐层累加重写多视角可变形采样，移除 `mmcv` 与 `THC/THCAtomics.cuh` | 与 CUDA 核最大误差 `8.79e-07`；权重 `strict=True` 1:1 对齐（`50.88M`） |
| **TensorRT 10.16 引擎** | 根治 Blackwell `sm_120` 下 FP16 `GridSample NaN`；零 `pycuda` INT8 熵校准 + 敏感层混合精度回退 | FP16 **`19.02 ms`（`52.56 Hz`，`11.02×`）**；INT8-Mixed **`89.3 MB`**（ADE `0.646 m`） |
| **动态 `SafetyGuard`** | 滚动时域恒速外推（CV）3D OBB 碰撞检测（`0–2 s` 硬门控 + `2–4 s` 软惩罚）+ 运动学边界与紧急制动兜底 | **`0.0%`** 真实动态碰撞、**`0.0%`** 误刹、**`0.632 m`** ADE（CPU `2.73 ms`） |
| **时延在环闭环验证** | 异步推理耗时与掉帧注入包装器（`LatencyClosedLoopWrapper`），量化部署提速对防碰撞的真实增益 | `212.0 ms` PyTorch 碰撞（`1.50 s`）→ `19.9 ms` TensorRT 安全刹停（`3.12 m`） |

## 系统架构

<p align="center">
  <img src="assets/architecture.svg" alt="TrajForge 端到端推理与安全架构图" width="100%"/>
</p>

## 实测基准

实测平台：**NVIDIA GeForce RTX 5090 Laptop GPU (24 GB, Blackwell `sm_120`)** · Ubuntu 24.04 (WSL2) · `PyTorch 2.11.0+cu128` · `TensorRT 10.16.1.11`，静态 `B=1`，加载官方 `sparsedrive_navsimv2_90p3.ckpt`（`50.88M` 参数），在波士顿 / 匹兹堡 / 新加坡三城共 **70 个独立真实 NAVSIM v2 场景**上评测（32 个独立场景专用于 INT8 熵校准）。完整测试协议与原始 JSON 见 [`docs/validation.md`](docs/validation.md)。

<p align="center">
  <img src="assets/benchmark_overview.png" alt="TrajForge RTX 5090 多精度与 SafetyGuard 实测对比" width="100%"/>
</p>

### 1. 多精度推理耗时与真实道路精度（70 场景）

| 推理后端 | 精度策略 | Mean (ms) | P95 (ms) | 吞吐 | 加速比 | 引擎体积 | NaN | Top-1 一致 | GT ADE@2s | 预测 EPDMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Eager | FP32 | 209.63 | 214.38 | 4.77 Hz | 1.00× | — | 0 | 100.0% | 0.636 m | 12.847 |
| TensorRT 10.16 | FP32 | 26.47 | 26.89 | 37.78 Hz | 7.92× | 248.0 MB | 0 | 100.0% | 0.636 m | 12.848 |
| **TensorRT 10.16** | **FP16（默认）** | **19.02** | **19.24** | **52.56 Hz** | **11.02×** | **116.1 MB** | **0** | **82.9%** | **0.645 m** | **12.848** |
| TensorRT 10.16 | INT8 Pure（全网） | 35.29 | 35.86 | 28.33 Hz | 5.94× | 178.1 MB | 0 | 0.0% | 0.964 m | 7.978 |
| **TensorRT 10.16** | **INT8 Mixed（回退）** | **22.02** | **22.48** | **45.41 Hz** | **9.52×** | **89.3 MB** | **0** | **10.0%** | **0.646 m** | **12.856** |

### 2. `SafetyGuard` 真实道路消融实验（TensorRT FP16，70 场景）

| 决策策略 | GT ADE@2s | 真实动态碰撞 (2s) | CV 碰撞 (4s) | 运动学越界 | 峰值 Jerk | 改选率 | 兜底急刹率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Raw Argmax` | 0.645 m | 1.4% | 15.7% | 5.7% | 2.81 m/s³ | 0.0% | 0.0% |
| `SafetyGuard (Kin + Risk)` | 0.634 m | 1.4% | 15.7% | **0.0%** | 2.52 m/s³ | 10.0% | **0.0%** |
| `SafetyGuard (静态 3D 框, 4s)` | 0.998 m | **0.0%** | 5.7% | **0.0%** | 2.86 m/s³ | 27.1% | 11.4% |
| `SafetyGuard (动态 CV 硬门控, 4s)` | 0.905 m | **0.0%** | **2.9%** | **0.0%** | 2.74 m/s³ | 28.6% | 8.6% |
| **`SafetyGuard (滚动时域动态 CV, 2s 硬 + 4s 软)`** | **0.632 m** | **0.0%** | **8.6%** | **0.0%** | **2.44 m/s³** | 24.3% | **0.0%** |

### 3. 时延在环急切入闭环验证（`obs_init_x=12.5 m`, `v_ego=12 m/s`）

| 运行时配置 | 注入延迟 | 闭环结果 | 最小障碍间距 | 2.4 s 有效规划数 | 平均规划时龄 | 峰值 Jerk |
|---|---:|:---:|---:|---:|---:|---:|
| PyTorch FP32（实测） | 212.01 ms | 碰撞（`1.50 s`） | 2.11 m | 6 | 308.3 ms | 260.0 m/s³ |
| **TensorRT FP16（实测）** | **19.87 ms** | **安全刹停** | **3.12 m** | **48** | **49.0 ms** | **130.0 m/s³** |

## 核心工程实践

<details>
<summary><strong>1. 根治 TensorRT FP16 <code>GridSample NaN</code> 数值溢出</strong></summary>
<br/>
直接开启 FP16 时，200 条轨迹打分全部输出 <code>NaN</code>，而 PyTorch AMP 正常。通过 13 层中间探针将根因锁死在 <code>project_points()</code>：相机后方点 <code>depth &lt;= 0</code> 被截断为 <code>1e-5</code> 后做透视除法 <code>u / depth</code> 突破 FP16 上限（<code>65,504</code>）溢出为 <code>±Inf</code>；TensorRT 融合 <code>GridSample</code> 遇到 <code>±Inf</code> 直接输出 <code>NaN</code>，后续乘以 <code>valid_mask=0</code> 仍得 <code>NaN * 0 = NaN</code>。改用 <code>torch.where(depth &gt; 1e-4, depth, 1.0)</code> 并在采样前清洗越界坐标后，实现 70 场景 <strong><code>0 NaN</code></strong> 与零截断告警。
</details>

<details>
<summary><strong>2. 全网 INT8 掉点与变慢分析及敏感层混合精度回退</strong></summary>
<br/>
逐阶段拆解显示 <code>97.1%</code> 耗时集中在非卷积的 <code>FactorizedDecoder</code>（几何投影、<code>GridSample</code>、注意力与归一化）。强行全网 INT8 PTQ 引入大量 Q/DQ 跨精度重排，反而拖慢至 <code>35.29 ms</code>（引擎膨胀至 <code>178.1 MB</code>）且 <code>ADE@2s</code> 崩塌至 <code>0.964 m</code>。仅对 <code>ResNet-34 + FPN</code> 视觉骨干量化 INT8、将解码器几何路径锁在 FP16、8 项 EPDMS 打分头锁在 FP32 后，引擎压至全组最小 <strong><code>89.3 MB</code></strong>（较 FP32 缩减 <code>64%</code>），且 <strong><code>ADE@2s = 0.646 m</code></strong>、延迟 <code>22.02 ms</code>。
</details>

<details>
<summary><strong>3. 滚动时域动态 CV 避障与 OpenScene 消失框瞬移清洗</strong></summary>
<br/>
将运动前车视为 4 s 静态框会引发 <code>11.4%</code> 跟车误刹；全程 4 s 线性 CV 硬门控在 2–4 s 区间仍会因他车转向/变速产生 <code>8.6%</code> 误刹。改为 <strong>2.0 s 近程硬约束（0.25 s 子步 3 圆足迹 vs. 旋转 OBB）+ 2.0–4.0 s 远程软清距惩罚</strong> 后，同时达成 <code>0.0%</code> 真实动态碰撞、<code>0.0%</code> 误刹与 <code>0.632 m</code> ADE（单帧 CPU <code>2.73 ms</code>）。同时在实测数据审计中定位到 OpenScene/NAVSIM 日志存在 <code>542/12,521</code> 个 <code>(0, 0)</code> 消失占位框及 <code>134</code> 个 <code>34–163 m/s</code> 有限差分速度毛刺，经 <code>sanitize_box_annotations()</code> 与 <code>SafetyGuard</code> 速度护栏清洗后人类真值轨迹碰撞率恢复为 <code>0/70</code>。
</details>

## 快速开始

### CPU 安装与测试（无需权重与 GPU）

```bash
pip install -e ".[dev]"
pytest
```

### `SafetyGuard` 极简调用示例

```python
from trajforge import DynamicObstacle, SafetyConfig, SafetyGuard

guard = SafetyGuard(SafetyConfig())
obstacles = [
    DynamicObstacle(cx=14.0, cy=0.0, length=4.6, width=2.0, yaw=0.0, vx=9.5, vy=0.0),
]
verdict = guard.select(
    candidate_trajectories,  # TensorRT / PyTorch 输出的 [200, 8, 3] 候选轨迹
    metric_logits,           # [8, 200] 8 项 EPDMS 子指标 logits
    ego_speed=10.0,
    dynamic_obstacles=obstacles,
)
selected_traj = verdict.trajectory  # [8, 3] 安全校验轨迹或确定性制动兜底轨迹
```

### GPU TensorRT 编译与真实 NAVSIM v2 复现

```bash
# 1. 拉取公开 SparseDriveV2 NAVSIM v2 权重与 k-means 轨迹词表
python scripts/prepare_assets.py

# 2. 导出静态图 ONNX、编译 TensorRT FP32/FP16 引擎并运行 LitL 急切入闭环压测
python scripts/benchmark_runtime.py --iters 150 --parity-samples 20

# 3. 运行 70 真实 NAVSIM v2 场景多精度（FP32/FP16/INT8）与 SafetyGuard 消融评测
python scripts/eval_navsim_real.py --calib-scenes 32 --bench-iters 150

# 4. 从实测 JSON 重新生成基准对比图
python scripts/plot_benchmarks.py
```

## 仓库结构

```text
TrajForge/
├── assets/                     # 矢量 Hero Banner、徽章、系统架构图、真实回放图与基准对比图
├── docs/validation.md          # 完整测试环境、量化排查复盘与消融报告
├── results/                    # 可复现的 JSON 实测数据归档
├── scripts/
│   ├── prepare_assets.py       # SparseDriveV2 公开权重与词表下载脚本
│   ├── benchmark_runtime.py    # ONNX 导出、TensorRT FP32/FP16 对齐与 LitL 闭环脚本
│   ├── eval_navsim_real.py     # 70 场景真实 NAVSIM v2 多精度与 SafetyGuard 评测脚本
│   └── plot_benchmarks.py      # 基于 JSON 自动生成 assets/benchmark_overview.png
├── src/trajforge/
│   ├── ops/                    # 零自定义 CUDA 算子的 ONNX 原生多视角可变形采样
│   ├── models/                 # MultiViewBackbone、FactorizedDecoder 与 strict 权重加载器
│   ├── deploy/                 # 静态 ONNX 导出器、零 pycuda INT8 校准器与 TensorRT 10 引擎封装
│   ├── safety/                 # 滚动时域动态 CV 3D 安全门控 (SafetyGuard)
│   ├── data/                   # 零 nuplan 依赖的 NAVSIM v2 加载器、框清洗与碰撞评测器
│   └── sim/                    # 异步时延在环闭环验证包装器 (LatencyClosedLoopWrapper)
└── tests/                      # 15 项纯 CPU 单元与算子数值对齐测试（GitHub Actions CI）
```

## 开源协议与致谢

本项目采用 [Apache License 2.0](LICENSE) 开源协议，兼容公开 **SparseDriveV2**（ECCV 2026）权重并在 **NAVSIM v2** 真实场景上完成验证；上游学术引用详见 [NOTICE.md](NOTICE.md)。

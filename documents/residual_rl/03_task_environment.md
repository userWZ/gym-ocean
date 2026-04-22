---
title: 多任务实验环境
version: 2.0.0
created: 2026-03-01
updated: 2026-04-19
author: Wang Zihao
status: draft
---

# 多任务实验环境

## 一、Gym-Ocean 仿真平台概述

Gym-Ocean 是一个面向水下航行器 (AUV) 导航与控制的 Gymnasium 兼容仿真平台。平台保留多类任务环境；当前 Residual RL 论文主线只启用 PathFollowing、Hover、TrajectoryTracking、TerrainFollowing 四个任务，Docking 暂缓。

| 能力 | 描述 |
|------|------|
| 主研究任务 | PathFollowing, Hover, TrajectoryTracking, TerrainFollowing |
| 扩展/暂缓任务 | Docking, DataCollection, TidalNav |
| 多种载具模型 | NTNU（轻量，推荐 RL）、Remus100（高保真）、TTAUV（重型） |
| 真实海洋环境 | JONSWAP 波谱、多尺度海流（平均流 + 涡旋 + 湍流）、GEBCO 海底地形 |
| 经典控制器库 | PID、MPC、LQR、SMC、LOS 导引律 |
| RL 框架集成 | Stable-Baselines3、OmniSafe、Safe RL Wrapper |

### 1.1 载具模型：NTNU AUV

所有实验使用 NTNU AUV 模型（推荐用于 RL 训练）：

| 参数 | 值 | 说明 |
|------|-----|------|
| 自由度 | 6-DOF | surge, sway, heave, roll, pitch, yaw |
| 质量 | ~30 kg | 含附加质量 |
| 最大推力 | 100 N | 前向推进 |
| 最大速度 | ~2 m/s | 巡航 |
| 积分器 | RK4 | 时间步 0.1s |
| 控制模式 | auto / manual | 2D 或 3D 动作空间 |

---

## 二、四个主实验任务

### 2.1 PathFollowing（主实验任务）

**目标**：沿预定义的 3D 路径航行，最小化横向偏差。

| 属性 | 详情 |
|------|------|
| 环境类 | `PathFollowingEnv` |
| 动作空间 | `[rudder, elevator]` (auto) 或 `[thrust, rudder, elevator]` (manual) |
| 观测空间 | 载具状态 + 航向/俯仰误差 + 海流 + 声纳 + 能量 |
| 基线控制器 | PID (`PIDBaselineController`) + MPC (`MPCController`) |
| 本研究难度 | calm → moderate → rough |
| 奖励 | 横向误差 + 航向跟踪 + 速度跟踪 + 能耗 + 碰撞惩罚 |

**为何选为主实验**：
- 最完整的经典控制器覆盖（PID + MPC）
- 有稳定的 calm / moderate / rough 配置
- 文献支撑强：Model-based Offline RL for AUV Path-Following (Drones 2025)
- PID 在简单场景足够好，但在复杂海流/障碍物下退化 → 残差修正价值显著

### 2.2 Hover（辅助任务 — 抗流验证）

**目标**：在目标位置悬停/驻留，抵抗海流扰动。

| 属性 | 详情 |
|------|------|
| 环境类 | `HoverEnv` |
| 动作空间 | `[rudder, elevator]` (auto) 或 `[thrust, rudder, elevator]` (manual) |
| 基线控制器 | PID (`HoverPIDBaselineController`) + LQR (`HoverLQRBaselineController`) |
| 奖励 | 位置误差 + 速度惩罚 + 姿态稳定 |

**在论文中的角色**：验证残差 RL 在 station-keeping 场景下的抗扰动能力。PID 在强海流下位置保持误差增大，残差修正可以学习前馈补偿。

### 2.3 TrajectoryTracking（辅助任务 — 时间约束）

**目标**：跟踪时间参数化轨迹，同时满足位置和时间约束。

| 属性 | 详情 |
|------|------|
| 环境类 | `TrajectoryTrackingEnv` |
| 动作空间 | 同上 |
| 基线控制器 | PD Tracker (`TrajectoryTrackingBaselineController`) |
| 奖励 | 位置跟踪 + 速度跟踪 + 姿态跟踪 + 平滑度 + 完成率 |

**在论文中的角色**：展示残差 RL 在有时间约束的任务中的优势。PD 跟踪器难以同时满足位置精度和时间进度要求。

### 2.4 TerrainFollowing（主实验任务 — 贴底航行）

**目标**：沿 3D 路径贴近海底航行，保持目标离底高度，同时避免地形碰撞和过大横向偏差。

| 属性 | 详情 |
|------|------|
| 环境类 | `TerrainFollowingEnv` |
| 动作空间 | 同上 |
| 基线控制器 | LOS-PID (`TerrainFollowingBaselineController`) |
| 奖励 | clearance error + 横向误差 + 障碍/地形安全 + 能耗/平滑度 |
| 难度 | calm / moderate / rough，其中 rough 标记为 stress test |

**在论文中的角色**：验证残差 RL 在强地形约束下是否能降低 clearance error、提升 progress，并保持 collision / unsafe termination 不高于 Pure PPO。

---

## 三、观测空间设计

### 3.1 通用观测结构

所有任务共享以下基础观测：

| 组件 | 维度 | 描述 |
|------|------|------|
| 载具状态 | 9 | 归一化的位置、姿态（roll/pitch/yaw）、速度（surge/sway/heave） |
| 海流速度 | 3 | 当前环境流速 (可选) |
| 声纳观测 | ~225 | 前视声纳网格的障碍物接近度 |
| 能量状态 | 3 | 累计能耗/瞬时功率/剩余能量 (可选) |

### 3.2 任务特有观测

| 任务 | 额外维度 | 描述 |
|------|---------|------|
| PathFollowing | +2 | 航向误差、俯仰误差 |
| Hover | +3 | 与目标的相对位置 (dx, dy, dz) |
| TrajectoryTracking | +6 | 参考点位置偏差 + 速度偏差 |
| TerrainFollowing | +1/+2 | 离底高度误差、横向误差/路径进度 |

### 3.3 残差 RL 增强观测

`ResidualRLWrapper` 在观测末尾附加基线控制器的输出：

| 模式 | 附加维度 | 描述 |
|------|---------|------|
| auto | +2 | `[rudder_base, elevator_base]` |
| manual | +3 | `[thrust_base, rudder_base, elevator_base]` |

让 RL agent 了解"基线打算做什么"，学习更有针对性的修正。

---

## 四、经典控制器基线

### 4.1 控制器总览

| 任务 | 控制器 | 类名 | 特点 |
|------|--------|------|------|
| PathFollowing | LOS + PID | `PIDBaselineController` | 航向/俯仰/速度三通道 PID |
| PathFollowing | MPC | `MPCController` | 滚动优化，10步预测窗 |
| Hover | Position PID | `HoverPIDBaselineController` | 位置/航向/深度三回路 |
| Hover | LQR | `HoverLQRBaselineController` | 离散时间 Riccati 最优反馈 |
| TrajectoryTracking | PD | `TrajectoryTrackingBaselineController` | 比例-微分跟踪 |
| TerrainFollowing | LOS + PID | `TerrainFollowingBaselineController` | 路径导引 + 离底高度控制 |

### 4.2 各控制器的已知局限

| 控制器 | 擅长 | 失效场景 |
|--------|------|---------|
| PathFollowing PID | 稳态路径跟踪 | 急转弯、强侧流、密集障碍 |
| Hover PID | 平静环境驻留 | 强海流扰动、位置偏移累积 |
| TrajTracking PD | 慢速轨迹跟踪 | 快速机动、时间约束紧 |
| TerrainFollowing LOS-PID | 平缓地形贴底航行 | 崎岖地形、强流、clearance 约束与横向误差冲突 |

这些已知局限正是残差 RL 的修正价值所在。

---

## 五、配置系统

### 5.1 YAML 配置层次

```
defaults.yaml → {task}/default.yaml → curriculum/{level}.yaml → 运行时覆盖
```

### 5.2 Residual RL 主实验配置

| 任务 | calm | moderate | rough |
|------|------|----------|-------|
| PathFollowing | `residual_rl/pf_calm` | `residual_rl/pf_moderate` | `residual_rl/pf_rough` |
| Hover | `residual_rl/hover_calm` | `residual_rl/hover_moderate` | `residual_rl/hover_strong` |
| TrajectoryTracking | `residual_rl/tt_calm` | `residual_rl/tt_moderate` | `residual_rl/tt_rough` |
| TerrainFollowing | `residual_rl/tf_calm` | `residual_rl/tf_moderate` | `residual_rl/tf_rough` |

### 5.3 辅助任务配置

Docking 的 `residual_rl/dock_*` 配置仍保留在仓库中，作为后续研究扩展使用；当前默认脚本、注册表和论文实验不会遍历这些配置。

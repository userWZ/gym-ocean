---
title: 多任务实验环境
version: 2.0.0
created: 2026-03-01
updated: 2026-03-01
author: Wang Zihao
status: draft
---

# 多任务实验环境

## 一、Gym-Ocean 仿真平台概述

Gym-Ocean 是一个面向水下航行器 (AUV) 导航与控制的 Gymnasium 兼容仿真平台，提供：

| 能力 | 描述 |
|------|------|
| 7 种任务环境 | PathFollowing, Hover, TrajectoryTracking, Docking, DataCollection, TerrainFollowing, TidalNav |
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

## 二、四大实验任务

### 2.1 PathFollowing（主实验任务）

**目标**：沿预定义的 3D 路径航行，最小化横向偏差。

| 属性 | 详情 |
|------|------|
| 环境类 | `PathFollowingEnv` |
| 动作空间 | `[rudder, elevator]` (auto) 或 `[thrust, rudder, elevator]` (manual) |
| 观测空间 | 载具状态 + 航向/俯仰误差 + 海流 + 声纳 + 能量 |
| 基线控制器 | PID (`PIDBaselineController`) + MPC (`MPCController`) |
| 课程阶段 | beginner → intermediate → advanced → proficient → expert |
| 奖励 | 横向误差 + 航向跟踪 + 速度跟踪 + 能耗 + 碰撞惩罚 |

**为何选为主实验**：
- 最完整的经典控制器覆盖（PID + MPC）
- 有成熟的课程学习配置（5 阶段）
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

### 2.4 Docking（辅助任务 — 精确控制）

**目标**：接近并对接水下对接站，要求精确的位置对准和方向对齐。

| 属性 | 详情 |
|------|------|
| 环境类 | `DockingEnv` |
| 动作空间 | 同上 |
| 基线控制器 | PID (`DockingPIDBaselineController`) |
| 奖励 | 距离 + 对准 + 碰撞惩罚 + 对接成功奖励 |
| 文献参考 | TD3+Visual Servoing (OCEANS 2025), PID training wheels |

**在论文中的角色**：验证残差 RL 在末段精确控制中的价值。PID 在远距离接近阶段表现合理，但在末段对准时缺乏精度。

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
| Docking | +4 | 对接站相对位置 + 对准角度 |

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
| Docking | Approach PID | `DockingPIDBaselineController` | 两阶段：接近 + 精确 |

### 4.2 各控制器的已知局限

| 控制器 | 擅长 | 失效场景 |
|--------|------|---------|
| PathFollowing PID | 稳态路径跟踪 | 急转弯、强侧流、密集障碍 |
| Hover PID | 平静环境驻留 | 强海流扰动、位置偏移累积 |
| TrajTracking PD | 慢速轨迹跟踪 | 快速机动、时间约束紧 |
| Docking PID | 远距离接近 | 末段精确对准、侧向偏移修正 |

这些已知局限正是残差 RL 的修正价值所在。

---

## 五、配置系统

### 5.1 YAML 配置层次

```
defaults.yaml → {task}/default.yaml → curriculum/{level}.yaml → 运行时覆盖
```

### 5.2 主实验配置（PathFollowing）

| 阶段 | 配置文件 | 海流 | 障碍物 | 路径复杂度 |
|------|---------|------|--------|-----------|
| beginner | `path_following/curriculum/beginner` | 无 | 无 | 简单直线 |
| intermediate | `path_following/curriculum/intermediate` | 弱 | 少量 | 曲线 |
| advanced | `path_following/curriculum/advanced` | 中 | 中等 | 复杂曲线 |
| proficient | `path_following/curriculum/proficient` | 强 | 密集 | 3D 曲线 |
| expert | `path_following/curriculum/expert` | 极强 | 密集 | 复杂 3D |

### 5.3 辅助任务配置

| 任务 | 配置文件 | 描述 |
|------|---------|------|
| Hover | `hover/benchmarks/hover_stability` | 标准悬停测试 |
| TrajectoryTracking | `trajectory_tracking/default` | 默认轨迹跟踪 |
| Docking | `docking/default` | 默认对接任务 |

---
title: 任务参考指南
version: 1.2.0
created: 2025-12-17
updated: 2026-03-31
author: Gym-Ocean Team
status: published
---

# 任务参考指南 (Task Reference)

本指南详细介绍了 Gym-Ocean 中各个任务环境的观测空间、动作空间及奖励函数设计。

## 1. 路径跟踪 (Path Following)

**环境 ID**: `Ocean-PathFollowing-v0`

### 1.1 任务描述
AUV 需要跟随预定义的三维路径（由一系列航路点组成），同时避开障碍物并抵抗洋流干扰。

### 1.2 观测空间 (Observation Space)
观测空间是一个连续的 Box 空间，默认约 38 维。

| 索引范围 | 名称 | 维度 | 描述 |
| :--- | :--- | :--- | :--- |
| `[0:9]` | 载具状态 | 9 | 归一化位置 (3)、姿态 (3)、速度 (3) |
| `[9:12]` | 洋流速度 | 3 | 当前位置的归一化洋流 (若 `observe_current`) |
| `[12:14]` | 跟踪误差 | 2 | `heading_error`, `pitch_error` (来自 PathFollower) |
| `[14:38]` | FLS 读数 | 24 | FLS 归一化距离读数 |
| `[38:41]` | 能量状态 | 3 | 归一化能量信息 (若 `energy_enabled`) |

> **注意**: 具体维度取决于 `observe_current`、`sonar` 配置和 `energy_enabled` 参数。

### 1.3 动作空间 (Action Space)

取决于 `thrust_mode` 配置：

**Manual Mode (默认)**:
- **维度**: 3 (Continuous)
- **范围**: `[-1, 1]`
- **含义**:
    1. `surge`: 纵向推力指令
    2. `pitch`: 俯仰力矩指令 (或垂直舵角)
    3. `yaw`: 偏航力矩指令 (或水平舵角)

**Auto Mode**:
- **维度**: 2 (Continuous)
- **范围**: `[-1, 1]`
- **含义**:
    1. `speed`: 目标巡航速度指令
    2. `heading`: 目标航向指令
- **说明**: 底层使用 PI 控制器将速度和航向指令转换为推力。

### 1.4 奖励函数 (Reward Function)

总奖励是以下组件的加权和：

1.  **Tracking Reward (跟踪奖励)**:
    $$ R_{track} = -k_{cte} e^2 - k_{head} \tilde{\chi}^2 - k_{pitch} \tilde{\upsilon}^2 + k_{prog} \Delta s $$
    - $e$: 横向跟踪误差 (Cross-track error)
    - $\tilde{\chi}$: 航向误差
    - $\tilde{\upsilon}$: 俯仰误差
    - $\Delta s$: 沿路径的进度增量

2.  **Obstacle Avoidance (避障惩罚)**:
    当障碍物距离小于阈值时给予负奖励。
    $$ R_{obs} = \begin{cases} -w_{obs} (1 - \frac{d}{d_{safe}}) & \text{if } d < d_{safe} \\ 0 & \text{otherwise} \end{cases} $$

3.  **Stability (稳定性惩罚)**:
    惩罚过大的横滚角 (Roll) 和角速度，鼓励平稳航行。

4.  **Energy (能耗惩罚)**:
    与推力大小成正比的负奖励。

5.  **Completion (完成奖励)**:
    到达终点时给予一次性大额奖励。

## 2. 悬停 (Hovering)

**环境 ID**: `Ocean-Hover-v0`

### 2.1 任务描述
AUV 需要在强洋流干扰下，保持在指定的三维坐标点，并维持特定的姿态（通常是水平）。

### 2.2 观测空间 (Observation Space)

默认约 42 维。

| 索引范围 | 名称 | 维度 | 描述 |
| :--- | :--- | :--- | :--- |
| `[0:9]` | 载具状态 | 9 | 归一化位置、姿态、速度 |
| `[9:12]` | 目标相对位置 | 3 | `(target - pos) / 50.0`，裁剪至 [-1, 1] |
| `[12:15]` | 洋流速度 | 3 | 归一化洋流 (若 `observe_current`) |
| `[15:39]` | FLS 读数 | 24 | FLS 归一化距离读数 |
| `[39:42]` | 能量状态 | 3 | 归一化能量 (若 `energy_enabled`) |

### 2.3 奖励函数
基于多组件加权：位置跟踪、姿态稳定、动作平滑、能量效率、碰撞惩罚、成功奖励。

$$ R = w_{pos} R_{pos} + w_{att} R_{att} + w_{smooth} R_{smooth} + w_{energy} R_{energy} $$

## 3. 轨迹跟踪 (Trajectory Tracking)

**环境 ID**: `Ocean-TrajectoryTracking-v0`

### 3.1 任务描述
AUV 需要跟踪一个随时间变化的参考状态 \(\mathbf{x}_{ref}(t)\)。与路径跟踪不同，这里有严格的时间约束。支持两种模式：时间参数化轨迹（trajectory 对象）或航点序列（waypoints）。

### 3.2 观测空间 (Observation Space)

默认约 48 维。

| 索引范围 | 名称 | 维度 | 描述 |
| :--- | :--- | :--- | :--- |
| `[0:9]` | 载具状态 | 9 | 归一化位置、姿态、速度 |
| `[9:12]` | 轨迹参考相对位置 | 3 | `(ref_pos - pos) / max_position_error`，裁剪至 [-1, 1] |
| `[12]` | 归一化进度 | 1 | trajectory 模式: `t/T`；waypoint 模式: `step/max_steps` |
| `[13:16]` | 洋流速度 | 3 | 归一化洋流 (若 `observe_current`) |
| `[16:40]` | FLS 读数 | 24 | FLS 归一化距离读数 |
| `[40:43]` | 能量状态 | 3 | 归一化能量 (若 `energy_enabled`) |

### 3.3 奖励函数
多组件加权：位置跟踪、速度跟踪、姿态跟踪、动作平滑、能量效率、碰撞惩罚、完成奖励。

## 4. 对接 (Docking)

**环境 ID**: `Ocean-Docking-v0`

### 4.1 任务描述
AUV 需要导航接近并对齐对接站，按指定方向进入对接区域。任务分为 approach（远距离接近）、alignment（粗对准）、docking（精对准）三个阶段。

### 4.2 观测空间 (Observation Space)

默认约 45 维。

| 索引范围 | 名称 | 维度 | 描述 |
| :--- | :--- | :--- | :--- |
| `[0:9]` | 载具状态 | 9 | 归一化位置、姿态、速度 |
| `[9:12]` | 对接站相对位置 | 3 | `(dock_pos - pos) / max_distance`，裁剪至 [-1, 1] |
| `[12:15]` | 接近方向 | 3 | 对接站 approach_direction 单位向量 |
| `[15:18]` | 洋流速度 | 3 | 归一化洋流 (若 `observe_current`) |
| `[18:42]` | FLS 读数 | 24 | FLS 归一化距离读数 |
| `[42:45]` | 能量状态 | 3 | 归一化能量 (若 `energy_enabled`) |

### 4.3 关键特点
- **阶段性**: 三阶段 (approach -> alignment -> docking)，距离和姿态误差阈值逐步收紧
- **精度要求**: 成功条件为 `distance <= docking_distance` 且 `alignment <= alignment_threshold`
- **对接站随机化**: 支持位置随机 (x/y/z 范围) 和方向随机 (固定/水平随机/3D 随机)

## 5. 观测空间维度对比

| 环境 | 默认维度 | 任务特定观测 | 说明 |
| :--- | :--- | :--- | :--- |
| PathFollowing | ~38 | 航向/俯仰误差 (2) | 来自 PathFollower 的 LOS 导引 |
| Hover | ~42 | 目标相对位置 (3) | `(target - pos) / 50.0` |
| TrajectoryTracking | ~48 | 轨迹参考位置 (3) + 进度 (1) | 参考点相对位置 + 归一化时间/步数进度 |
| Docking | ~45 | 对接站位置 (3) + 方向 (3) | 相对位置 + approach_direction |
| TargetTracking | ~49 | USBL 测量 (4) + 相对速度 (3) + 距离/闭合速度/稳定进度 (3) | 动态目标相对观测，非预定义参考轨迹 |

> 所有环境共享基础观测：载具状态 (9) + 洋流 (3, 可选) + FLS 传感器 (24) + 能量 (3, 可选)。任务特定观测插入在载具状态之后、洋流/FLS 之前。

## 6. 动态目标追踪 (Target Tracking)

**环境 ID**: `Ocean-TargetTracking-v0`

### 6.1 任务描述
AUV 需要追踪一个独立运动的目标，维持期望跟踪距离，并尽量让目标保持在传感器前向可观测区域内。与轨迹跟踪不同，参考目标不是预定义的 `p_d(t)`，而是运行时自主更新的外部实体。

### 6.2 观测空间 (Observation Space)

默认约 49 维。

| 索引范围 | 名称 | 维度 | 描述 |
| :--- | :--- | :--- | :--- |
| `[0:9]` | 载具状态 | 9 | 归一化位置、姿态、速度 |
| `[9:12]` | 洋流速度 | 3 | 归一化洋流 (若 `observe_current`) |
| `[12:16]` | USBL 测量 | 4 | `range`, `azimuth`, `elevation`, `quality` |
| `[16:19]` | 相对速度 | 3 | 目标相对载具的 body-frame 速度 |
| `[19]` | 距离误差 | 1 | `(distance - target_distance) / tolerance` |
| `[20]` | 闭合速度 | 1 | 相对目标的径向速度 |
| `[21]` | 稳定追踪进度 | 1 | `stable_steps / hold_duration` |
| `[22:46]` | FLS 读数 | 24 | FLS 归一化距离读数（若 `enable_fls`） |
| `[46:49]` | 能量状态 | 3 | 归一化能量 (若 `energy_enabled`) |

### 6.3 奖励函数
多组件加权：距离带跟踪、方位对齐、速度匹配、可观测性、动作平滑、能耗、碰撞惩罚、成功奖励。

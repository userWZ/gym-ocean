---
title: 任务参考指南
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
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
观测空间是一个连续的 Box 空间，维度取决于配置（默认约 239 维，若使用特征提取则更少）。

| 索引范围 | 名称 | 描述 | 单位 |
| :--- | :--- | :--- | :--- |
| `[0:3]` | 相对位置 | AUV 相对于下一个航路点的局部坐标 (x, y, z) | m |
| `[3:6]` | 姿态 | Roll, Pitch, Yaw (相对于路径切向的误差) | rad |
| `[6:9]` | 速度 | Surge, Sway, Heave, Roll Rate, Pitch Rate, Yaw Rate (部分可能被省略或归一化) | m/s, rad/s |
| `[9:12]` | 洋流信息 | 当前位置的洋流速度 (u, v, w) | m/s |
| `[12:14]` | 跟踪误差 | Cross-track error, Heading error | m, rad |
| `[14:]` | 声纳读数 | 避障声纳阵列的距离读数 (默认 15x15 束) | 归一化 (0-1) |

> **注意**: 具体维度取决于 `observe_current` (是否观测洋流) 和 `sonar` (声纳配置) 等参数。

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

### 2.2 关键区别
- **观测**: 包含相对于目标点的距离向量。
- **奖励**: 基于距离目标点的欧氏距离的负值。
    $$ R = -w_{dist} \| \mathbf{p} - \mathbf{p}_{target} \|^2 - w_{att} \| \mathbf{\Theta} \|^2 $$

## 3. 轨迹跟踪 (Trajectory Tracking)

**环境 ID**: `Ocean-TrajectoryTracking-v0`

### 3.1 任务描述
AUV 需要跟踪一个随时间变化的参考状态 $\mathbf{x}_{ref}(t)$。与路径跟踪不同，这里有严格的时间约束。

### 3.2 关键区别
- **观测**: 包含当前时刻参考轨迹点的状态误差。
- **奖励**: 惩罚位置误差和速度误差。

## 4. 对接 (Docking)

**环境 ID**: `Ocean-Docking-v0`

### 4.1 任务描述
AUV 需要导航进入一个漏斗形的对接站。

### 4.2 关键区别
- **阶段性**: 任务通常分为“接近”和“末端对接”两个阶段。
- **精度要求**: 末端对接对位置和姿态的精度要求极高。
- **碰撞模型**: 对接站内部的碰撞检测更为精细。

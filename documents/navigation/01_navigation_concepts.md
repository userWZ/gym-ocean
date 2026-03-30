---
title: 导航核心概念
version: 2.0.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 导航核心概念

本文档阐述 Gym-Ocean 导航系统中的核心概念。

## 1. Path Following vs Trajectory Tracking

| 特性 | Path Following (路径跟随) | Trajectory Tracking (轨迹跟踪) |
|------|---------------------------|--------------------------------|
| **定义** | 跟随几何路径 $\mathbf{p}(u)$，**不**受时间约束 | 跟随时间参数化轨迹 $\mathbf{p}_d(t)$，**受**时间约束 |
| **参数变量** | 弧长参数 $u$ | 时间参数 $t$ |
| **控制目标** | 最小化横向误差 $e_{ct}$ 和高度误差 $h$ | 最小化位置误差 $\mathbf{p}(t) - \mathbf{p}_d(t)$ 和速度误差 |
| **速度约束** | 速度可自由调节（定速巡航或自适应） | 需要跟踪期望速度 $\mathbf{v}_d(t)$ |
| **制导方式** | LOS 制导（PathFollower / PathProgressTracker） | LOS 制导（TrajectoryTracker） |
| **典型应用** | 巡航、海底测绘、地形跟随 | 编队飞行、时间关键任务 |

### 两者共享同一 LOS 制导律

这是 Gym-Ocean 导航架构的核心设计：**路径跟踪和轨迹跟踪使用完全相同的 LOS 制导律**，区别仅在于参考源的参数化方式。

```
# 相同的 LOS 制导律
desired_heading = ref_heading + arctan2(-cross_track_error, Δ)
desired_pitch   = ref_pitch   + arctan2(altitude_error, √(e² + Δ²))
heading_error   = ssa(vehicle_yaw - desired_heading)
pitch_error     = ssa(vehicle_pitch - desired_pitch)
```

| | PathFollower / PathProgressTracker | TrajectoryTracker |
|---|---|---|
| 参考源 | `path(u)` — 弧长参数化 | `trajectory(t)` — 时间参数化 |
| 驱动变量 | `progress`（单调递增弧长参数） | `t`（仿真时间） |
| LOS 制导 | 相同 | 相同 |

### 为什么统一使用 LOS 制导？

1. **直接信号**：LOS 给 agent 提供"应该往哪转才能回到参考路径/轨迹上"的直接信号，而不是让 agent 从原始位置误差中自己推导。
2. **角度连续**：`heading_error` 和 `pitch_error` 相对于 LOS 修正方向而非参考切线方向，在偏离较大时信号更有意义。
3. **训练效率**：与 TT_OA（另一个轨迹跟踪实现）的对比验证了 LOS 制导对 DRL 训练效率的关键作用。

## 2. 航向 (Heading) vs 速度向量 (Velocity Vector)

### 2.1 期望航向/俯仰 (Desired Heading/Pitch)
* **含义**：告诉 AUV **朝哪个方向指**（姿态控制）。
* **输出模块**：`PathFollower` / `PathProgressTracker` / `TrajectoryTracker`。
* **物理量**：角度 (rad)。
* **关键**：heading_error / pitch_error 是相对于 **LOS 修正方向**，不是参考切线。

### 2.2 期望速度 (Desired Velocity)
* **含义**：告诉 AUV **以多快的速度向哪个方向运动**。
* **来源**：`Trajectory.velocity(t)` 提供世界系速度向量。
* **物理量**：速度向量 [vx, vy, vz] (m/s)。

> **关键点**：LOS 制导只输出期望航向（用于纠正位置偏差），不强制规定速度大小。速度大小由独立的巡航控制器或 RL agent 管理。

## 3. 速度 (Speed) vs 速度向量 (Velocity)

### 3.1 标量速度控制 (Speed Control)
* **场景**：Path Following / Terrain Following 任务。
* **实现**：`speed_error = clip((cruise_speed - u) / 2, -1, 1)`
* **特点**：只控制前向速度大小，方向由 LOS 制导负责。

### 3.2 向量速度跟踪 (Velocity Tracking)
* **场景**：Trajectory Tracking 任务。
* **实现**：`velocity_error = R(η) · v_body - v_d(t)`
* **特点**：同时关注大小和方向，与位置控制耦合。

## 4. 坐标系定义

### 4.1 北东地坐标系 (NED)
* **类型**：惯性坐标系 (Inertial Frame)。
* **定义**：$x$ 指向北，$y$ 指向东，$z$ 指向下（深度为正）。
* **用途**：定义全局位置、路径点。

### 4.2 体坐标系 (Body Frame)
* **类型**：随动坐标系。
* **定义**：原点在 AUV 重心，$x$ 轴指向船头，$y$ 轴指向右舷，$z$ 轴指向船底。
* **用途**：定义传感器数据、推力方向、线速度 $[u, v, w]$。

### 4.3 路径坐标系 (Serret-Frenet Frame)
* **类型**：参考坐标系。
* **定义**：原点在参考路径/轨迹上的最近点，$x_p$ 沿切线方向，$y_p$ 横向，$z_p$ 垂直。
* **用途**：LOS 制导计算横向误差 (cross_track_error) 和高度误差 (altitude_error)。
* **构造**：`R_path = Rz(heading) · Ry(pitch)`，`error_path = R_path^T · (pos - ref_pos)`

## 5. 导航组件总览

```
navigation/
├── path_follower.py          # PathFollower: 路径跟踪 LOS 制导
├── path_progress_tracker.py  # PathProgressTracker: 统一路径进度 + LOS
└── trajectory_tracker.py     # TrajectoryTracker: 轨迹跟踪 LOS 制导

generation/
├── trajectory_generator.py   # Trajectory 类 + 各种轨迹生成器
├── path_generator.py         # PathGenerator: 航点 → QPMI 平滑路径
└── waypoint_generator.py     # 航点生成函数
```

**设计原则**：
- `generation/` 负责 **"是什么"** — 路径/轨迹的定义与生成
- `navigation/` 负责 **"怎么跟"** — 运行时 LOS 制导与进度管理

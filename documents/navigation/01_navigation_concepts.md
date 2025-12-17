---
title: 导航核心概念
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: stable
author: Gym-Ocean Team
---

# 导航核心概念

本文档阐述了 Gym-Ocean 导航系统中的核心概念，包括控制策略的对比、速度定义的区别以及坐标系统的使用。

## 1. Path Following vs Trajectory Tracking

在水下机器人的控制中，区分 **Path Following (路径跟随)** 和 **Trajectory Tracking (轨迹跟踪)** 至关重要。

| 特性 | Path Following (路径跟随) | Trajectory Tracking (轨迹跟踪) |
|------|---------------------------|--------------------------------|
| **定义** | 跟随几何路径 $\mathbf{p}(s)$，**不**受时间约束 | 跟随时间参数化轨迹 $\mathbf{p}(t)$，**受**时间约束 |
| **参数变量** | 空间参数 $s$ (如路径长度) | 时间参数 $t$ |
| **控制目标** | 最小化横向误差 $e$ 和高度误差 $h$ | 最小化位置误差 $\mathbf{p}(t) - \mathbf{p}_d(t)$ 和速度误差 |
| **速度约束** | 速度可自由调节（如定速巡航或自适应） | 必须严格跟踪期望速度 $\mathbf{v}_d(t)$ |
| **典型应用** | 巡航、海底测绘、避障 | 编队飞行、拦截、时间关键任务 |
| **Gym-Ocean 选择** | **默认主选方案** (灵活性高，适合 RL) | 用于特殊的时间同步任务 |

### 为什么推荐 Path Following？
1.  **容错性**：如果因为避障偏离了路径，可以随时重新切入，而 Trajectory Tracking 会因为时间误差累积导致无法挽回的错误。
2.  **灵活性**：允许 RL 智能体或底层控制器自由调节速度（例如为了节能或避障），而不违反任务约束。
3.  **解耦设计**：将“走哪条路”（空间）和“走多快”（速度）解耦，降低了控制的复杂度。

## 2. 航向 (Heading) vs 速度向量 (Velocity Vector)

在代码实现中，很容易混淆“期望方向”和“期望速度”。

### 2.1 期望航向/俯仰 (Desired Heading/Pitch)
*   **含义**：告诉 AUV **朝哪个方向指**（姿态控制）。
*   **输出模块**：`PathFollower`。
*   **物理量**：角度 (rad)。
*   **类比**：指南针指示“向东走”。

### 2.2 期望速度 (Desired Velocity)
*   **含义**：告诉 AUV **以多快的速度向哪个方向运动**（速度控制）。
*   **输出模块**：`TrajectoryTracker`。
*   **物理量**：速度向量 [vx, vy, vz] (m/s)。
*   **类比**：指令“以 5km/h 向东走”。

> **关键点**：标准的 Path Following 算法只输出期望航向（用于纠正位置偏差），不强制规定速度大小。速度大小通常由独立的巡航控制器（Cruise Controller）管理。

## 3. 速度 (Speed) vs 速度向量 (Velocity)

Gym-Ocean 支持两种层级的速度控制：

### 3.1 标量速度控制 (Speed Control)
*   **目标**：保持恒定的前向速度 $u$ (Surge speed)。
*   **实现**：`Speed Error = Target Speed - Current Surge Speed`。
*   **场景**：大多数 Path Following 任务（如 `cruise_speed=1.5 m/s`）。
*   **特点**：只控制大小，方向由航向控制器负责。

### 3.2 向量速度跟踪 (Velocity Tracking)
*   **目标**：跟踪 3D 速度向量 $\mathbf{v}_d(t)$。
*   **实现**：`Velocity Error = Vector_d(t) - Vector_current`。
*   **场景**：Trajectory Tracking 任务。
*   **特点**：同时控制大小和方向，与位置控制强耦合。

## 4. 坐标系定义

理解坐标系对于导航算法至关重要。

### 4.1 北东地坐标系 (NED)
*   **类型**：惯性坐标系 (Inertial Frame)。
*   **定义**：$x$ 指向北，$y$ 指向东，$z$ 指向下（深度为正）。
*   **用途**：定义全局位置、路径点。

### 4.2 体坐标系 (Body Frame)
*   **类型**：随动坐标系。
*   **定义**：原点在 AUV 重心，$x$ 轴指向船头，$y$ 轴指向右舷，$z$ 轴指向船底。
*   **用途**：定义传感器数据、推力方向、线速度 $[u, v, w]$。

### 4.3 路径坐标系 (Serret-Frenet Frame)
*   **类型**：参考坐标系。
*   **定义**：原点在路径上的最近点，$x_p$ 沿切线方向，$y_p$ 垂直于路径。
*   **用途**：计算横向误差 (Cross-track error) 和高度误差 (Altitude error)。

## 5. 总结

在 Gym-Ocean 中，我们主要采用 **Path Following** 架构：
1.  **路径模块**：计算空间误差（NED -> Path Frame）。
2.  **制导模块 (LOS)**：将空间误差转换为期望航向/俯仰（Path Frame -> Body Frame target）。
3.  **速度模块**：独立维持巡航速度（Scalar Speed Control）。
4.  **底层控制**：执行机构根据姿态误差和速度误差动作。

这种分层架构提供了最大的灵活性，特别适合强化学习任务（RL Agent 可以接管其中任意一层，如直接输出动作或输出期望航向）。

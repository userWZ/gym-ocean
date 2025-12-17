---
title: 轨迹跟踪模块
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: stable
author: Gym-Ocean Team
---

# 轨迹跟踪模块 (Trajectory Tracking)

轨迹跟踪 (Trajectory Tracking) 是一种比 Path Following 更严格的导航方式，要求 AUV 不仅在空间上对齐，还要在时间上严格同步。

## 1. 为了什么？

### 1.1 核心需求
*   **编队控制**：多个 AUV 需要在 $t=10s$ 时同时到达指定队形位置。
*   **时空约束**：需要在特定时间窗口内通过某个闸门。
*   **动作复现**：精确重现预先录制的带有速度变化的轨迹。

### 1.2 "严格"的代价
轨迹跟踪引入了**时变参考信号**：
$$
\mathbf{r}(t) = [\mathbf{p}_d(t), \mathbf{v}_d(t), \mathbf{a}_d(t)]
$$
这意味着如果 AUV 因为任何原因（如避障、水流干扰）滞后了 1 秒，它必须**加速赶上**，而不能像 Path Following 那样只是稍微晚一点到达。

## 2. 数学模型

### 2.1 误差定义
不同于 Path Following 的横向误差，Trajectory Tracking 使用全程误差：

*   **位置误差**：$\mathbf{\tilde{p}}(t) = \mathbf{p}(t) - \mathbf{p}_d(t)$
*   **速度误差**：$\mathbf{\tilde{v}}(t) = \mathbf{v}(t) - \mathbf{v}_d(t)$ (关键!)

### 2.2 控制律设计
通常采用 **PD 控制 + 前馈控制 (Feedforward)**：

$$
\mathbf{a}_{\text{cmd}} = \mathbf{a}_d(t) - \mathbf{K}_p \mathbf{\tilde{p}}(t) - \mathbf{K}_d \mathbf{\tilde{v}}(t)
$$

*   $\mathbf{a}_{\text{cmd}}$：计算出的指令加速度。
*   $\mathbf{a}_d(t)$：**前馈项**，利用已知的期望加速度，提高跟踪性能。
*   $\mathbf{K}_p, \mathbf{K}_d$：比例和微分增益矩阵。

## 3. 避障冲突分析

在包含随机障碍物的环境中，轨迹跟踪面临严峻挑战。

### 3.1 "刚性约束" vs "避障需求"
*   **轨迹跟踪器**："你必须在 $t=5s$ 时处于位置 A，速度为 2m/s。"
*   **避障系统**："前方有障碍！必须减速并向右转！"

这两个指令是**直接冲突**的：
1.  如果听避障的：减速 => 产生巨大的纵向速度误差 => 控制器试图猛烈加速纠正 => 可能撞上障碍。
2.  如果听跟踪的：保持速度 => 撞上障碍。

### 3.2 解决方案
在 Gym-Ocean 中，针对随机障碍物环境，我们**强烈推荐使用 Path Following + 局部避障**，而不是 Trajectory Tracking。

如果必须使用 Trajectory Tracking（如编队避障），则需要复杂的**动态轨迹重规划 (Dynamic Trajectory Replanning)** 系统：
1.  感知到障碍。
2.  在 $t_{\text{current}}$ 到 $t_{\text{future}}$ 之间重新生成一条无碰撞的、满足动力学约束的 $\mathbf{p}_d(t)$。
3.  跟踪器切换到新轨迹。

## 4. 实现指南

### 4.1 如何获取期望速度？
期望速度 $\mathbf{v}_d(t)$ 不能随意指定，必须是期望位置的导数：
$$
\mathbf{v}_d(t) = \frac{d\mathbf{p}_d(t)}{dt}
$$
通常使用样条插值 (如 Cubic Spline) 对离散航点进行平滑，从而可以解析求出任意时刻的一阶导数（速度）和二阶导数（加速度）。

### 4.2 坐标系转换
注意 $\mathbf{v}_d(t)$ 通常在 NED 坐标系下计算，而 AUV 的传感器测量值 $\mathbf{v}$ 通常在 Body 坐标系。计算误差前必须统一坐标系。

$$
\mathbf{\tilde{v}}_{\text{NED}} = \mathbf{R}(\eta) \mathbf{v}_{\text{body}} - \mathbf{v}_{d, \text{NED}}
$$

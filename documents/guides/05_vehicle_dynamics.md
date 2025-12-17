---
title: 载具动力学指南
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: Gym-Ocean Team
status: published
---

# 载具动力学指南 (Vehicle Dynamics)

本指南介绍了 Gym-Ocean 中使用的水下航行器（AUV）动力学模型。

## 1. 状态空间 (State Space)

所有载具均使用标准的 12 维状态向量，遵循 SNAME (1950) 规范：

$$ \mathbf{x} = [\eta^T, \nu^T]^T $$

### 1.1 位姿向量 $\eta$ (Earth-fixed frame)
- $x, y, z$: 北、东、下 (NED) 坐标系中的位置 (m)。
- $\phi, \theta, \psi$: 滚转 (Roll)、俯仰 (Pitch)、偏航 (Yaw) 角 (rad)。

### 1.2 速度向量 $\nu$ (Body-fixed frame)
- $u, v, w$: 纵向 (Surge)、横向 (Sway)、垂向 (Heave) 线速度 (m/s)。
- $p, q, r$: 滚转 (Roll)、俯仰 (Pitch)、偏航 (Yaw) 角速度 (rad/s)。

## 2. 运动方程 (Equations of Motion)

刚体动力学方程如下：

$$ \mathbf{M}\dot{\nu} + \mathbf{C}(\nu)\nu + \mathbf{D}(\nu)\nu + \mathbf{g}(\eta) = \tau + \tau_{current} $$

- **$\mathbf{M}$**: 质量矩阵 (包含附加质量)。
- **$\mathbf{C}(\nu)$**: 科里奥利及向心力矩阵。
- **$\mathbf{D}(\nu)$**: 阻力矩阵 (线性 + 二次阻力)。
- **$\mathbf{g}(\eta)$**: 重力与浮力恢复力向量。
- **$\tau$**: 推进器产生的控制力/力矩。
- **$\tau_{current}$**: 洋流作用力。

## 3. 可用载具模型

### 3.1 NTNU AUV
- **原型**: 挪威科技大学开发的轻型 AUV。
- **特点**:
    - 欠驱动 (Underrated): 主要控制 Surge, Pitch, Yaw。
    - 自动稳定 Roll。
    - 适合路径跟踪和长距离巡航。
- **参数**:
    - 质量: ~18 kg
    - 长度: 1.08 m
    - 推进器: 尾部螺旋桨 + 舵面 (Fin) 控制。

### 3.2 Remus 100
- **原型**: Hydroid Remus 100。
- **特点**:
    - 广泛使用的商用 AUV。
    - 动力学模型经过实测数据验证，精度更高。
- **参数**:
    - 质量: ~32 kg
    - 长度: 1.6 m

### 3.3 TT AUV (Trajectory Tracking AUV)
- **特点**: 全驱动或过驱动配置，专为高精度轨迹跟踪设计。
- **配置**: 通常配备多个矢量推进器，可实现 6 自由度控制（或接近 6 自由度）。

## 4. 推进器配置 (Thruster Configuration)

载具的控制输入 $\mathbf{u}$ 通过推力分配矩阵 (TAM) 映射到力/力矩向量 $\tau$：

$$ \tau = \mathbf{B} \mathbf{u} $$

- **$\mathbf{u}$**: 推进器转速或舵角指令。
- **$\mathbf{B}$**: 推力配置矩阵。

在 `manual` 控制模式下，强化学习 Agent 直接输出 $\mathbf{u}$（归一化到 [-1, 1]）。

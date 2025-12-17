---
title: 环境详情指南
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: Gym-Ocean Team
status: published
---

# 环境详情指南 (Environment Details)

本指南详细介绍了 Gym-Ocean 的物理环境模拟，包括洋流模型、障碍物生成和地形系统。

## 1. 洋流系统 (Ocean Currents)

Gym-Ocean 采用多尺度洋流模型，模拟真实海洋环境的复杂性。总流速 $\mathbf{V}_{total}$ 由三部分组成：

$$ \mathbf{V}_{total} = \mathbf{V}_{mean} + \mathbf{V}_{eddy} + \mathbf{V}_{turb} $$

### 1.1 平均流 (Mean Current)
- **描述**: 大尺度的背景流，通常由潮汐或地转流引起。
- **模型**:
    - 水平分量：随深度衰减。
    - 垂直分量：通常较小或为零。
    - 时间变化：可包含潮汐振荡成分。
- **配置**: 可设置流速大小、方向、垂直剖面类型。

### 1.2 中尺度涡旋 (Mesoscale Eddies)
- **描述**: 模拟海洋中的涡旋结构。
- **模型**: 随机分布的 Rankine 或 Lamb-Oseen 涡旋。
- **特性**:
    - 具有特定的中心位置、半径和强度。
    - 随时间缓慢漂移。
- **影响**: 造成局部的流场旋转和剪切。

### 1.3 小尺度湍流 (Turbulence)
- **描述**: 快速变化的随机扰动。
- **模型**: 基于 Gauss-Markov (Ornstein-Uhlenbeck) 过程。
- **公式**: $\dot{\mathbf{v}} = -\beta \mathbf{v} + \sigma \mathbf{w}$
    - $\beta$: 相关时间常数的倒数。
    - $\sigma$: 噪声强度。
    - $\mathbf{w}$: 白噪声。

## 2. 障碍物系统 (Obstacles)

环境支持多种类型的障碍物，用于测试避障算法。

### 2.1 几何障碍物
- **球体 (Sphere)**: 最基础的障碍物，用于快速碰撞检测。
- **圆柱体 (Cylinder)**: 模拟管道、立柱等。
- **立方体 (Box)**: 模拟人工结构。

### 2.2 生成策略
- **随机分布**: 在空间内随机撒点。
- **路径相关**: 沿着预设路径生成障碍物，确保任务难度。
- **动态障碍物**: 支持移动的障碍物（如其他船只或海洋生物）。

## 3. 地形系统 (Terrain)

用于 `TerrainFollowing` 任务或作为海底边界。

### 3.1 生成方法
- **Perlin Noise**: 生成连续、自然的起伏地形。
- **JONSWAP 谱**: 虽然主要用于波浪，但也可用于生成类似沙波的海底形态。
- **真实数据**: 支持加载 GEBCO 等格式的真实海底高程数据（需额外配置）。

### 3.2 碰撞检测
地形被建模为高度场 $z = h(x, y)$。碰撞检测通过比较 AUV 的深度 $z_{auv}$ 与地形高度 $h(x_{auv}, y_{auv})$ 实现。

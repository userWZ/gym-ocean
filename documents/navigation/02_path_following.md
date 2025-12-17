---
title: 路径跟随模块
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: stable
author: Gym-Ocean Team
---

# 路径跟随模块 (Path Following)

Path Following 是 Gym-Ocean 中处理导航任务的核心机制。本模块负责计算车辆相对于预设路径的偏差，并生成制导指令以修正这些偏差。

## 1. 问题定义

### 1.1 目标
给定一条空间参数化路径 $\mathbf{p}(s)$，控制 AUV 收敛到该路径并沿其运动。
*   **不考虑时间**：我们不关心 AUV 在何时到达何处。
*   **关注几何收敛**：最小化位置偏差。

### 1.2 误差定义
在路径坐标系 (Serret-Frenet Frame) 中定义的误差：

*   **Cross-track Error ($e$)**：横向误差，即车辆偏离路径左右的距离。
    *   $e > 0$：车辆在路径左侧。
    *   $e < 0$：车辆在路径右侧。
*   **Altitude Error ($h$)**：高度误差，即车辆偏离路径上下的距离。
    *   $h > 0$：车辆在路径上方。
    *   $h < 0$：车辆在路径下方。

## 2. PathFollower 组件

`PathFollower` 类是实现路径跟随逻辑的核心组件。

### 2.1 核心算法：视线制导 (LOS)
采用 Line-of-Sight (LOS) 算法将位置误差转换为期望的姿态角。

$$
\chi_d = \chi_p + \arctan\left(\frac{-e}{\Delta}\right)
$$

$$
\upsilon_d = \upsilon_p + \arctan\left(\frac{h}{\sqrt{e^2 + \Delta^2}}\right)
$$

其中：
*   $\chi_p, \upsilon_p$：路径切线方向的航向角和俯仰角。
*   $\Delta$ (Lookahead Distance)：前视距离，决定收敛的平滑度。
    *   $\Delta$ 大：收敛慢，轨迹平滑。
    *   $\Delta$ 小：收敛快，可能产生振荡。

### 2.2 接口说明

```python
class PathFollower:
    def __init__(self, lookahead_distance=10.0, cruise_speed=1.5, enable_speed_control=True):
        ...

    def update(self, position, velocity, attitude, path, progress):
        """
        计算跟踪误差和制导指令。
        
        Args:
            position (np.ndarray): [x, y, z]
            velocity (np.ndarray): [u, v, w] (体坐标系)
            attitude (np.ndarray): [roll, pitch, yaw]
            path (Path3D): 路径对象
            progress (float): 当前路径进度 s
            
        Returns:
            dict: 包含各种误差和期望值的字典
        """
```

### 2.3 输出数据
`update()` 方法返回的字典包含：
*   **误差**：`cross_track_error`, `altitude_error`, `heading_error`, `pitch_error`
*   **期望值**：`desired_heading`, `desired_pitch`
*   **速度信息** (如果启用): `speed_error`, `cruise_speed`

## 3. 速度控制 (Cruise Control)

虽然 Path Following 主要关注空间位置，但 `PathFollower` 也集成了可选的定速巡航功能。

### 3.1 工作模式
通过构造函数中的 `enable_speed_control` 参数控制：

| 模式 | 参数设置 | 行为 | 适用场景 |
|------|----------|------|----------|
| **定速巡航** | `True` | 计算 `speed_error = (cruise - u)/2` | 需要保持恒定速度的任务 |
| **纯路径跟随** | `False` | 不计算速度误差，忽略 `velocity` 输入 | 速度由 RL Agent 或其他逻辑自由控制 |

### 3.2 速度误差计算
$$
e_u = \text{clip}\left(\frac{u_{\text{cruise}} - u}{2}, -1, 1\right)
$$
*   只关注纵向速度 $u$ (Surge)。
*   结果归一化到 $[-1, 1]$ 之间，方便直接作为 RL 的观测或 PID 控制器的输入。

## 4. 在任务系统中的角色

`PathFollower` 连接了底层环境和上层任务：

1.  **Environment**：调用 `path_follower.update()` 更新状态。
2.  **Observation**：将 `heading_error` 等作为观测值传给 Agent。
3.  **Task (Reward)**：利用 `cross_track_error` 计算奖励函数（偏差越小奖励越高）。

这种解耦设计使得我们可以轻松更换路径算法而不影响整个任务结构。

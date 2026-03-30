---
title: 工具函数模块
version: 1.2.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 工具函数模块

`utils/` 模块提供路径插值、控制器和几何计算等工具函数。

## 模块结构

```
utils/
├── QPMI.py           # 路径平滑插值
├── controllers.py    # 控制器工具
├── geomutils.py      # 几何工具
└── energy_analysis.py # 能量分析
```

---

## QPMI（路径插值）

Quintic Polynomial Motion Interpolation，用于生成平滑的 3D 路径。

```python
from gym_ocean.utils import QPMI

# 创建插值器（可指定查找表分辨率）
qpmi = QPMI(waypoints, lut_resolution=2000)

# 获取路径点
path_length = qpmi.get_total_length()
position = qpmi.get_position(s)  # s ∈ [0, path_length]
tangent = qpmi.get_tangent(s)
curvature = qpmi.get_curvature(s)
```

### 方法

| 方法 | 说明 |
|------|------|
| `get_total_length()` | 路径总长度 |
| `get_position(s)` | 路径上 s 处的位置 |
| `get_tangent(s)` | s 处的切线方向 |
| `get_curvature(s)` | s 处的曲率 |
| `get_closest_u(position, wp_idx)` | 最近弧长参数查询 |
| `get_closest_position(position, wp_idx)` | 最近点查询 |

> 最近点查询使用 `scipy.optimize.fminbound` 在分段区间内精确搜索。注意：在 PathFollowingEnv / TerrainFollowingEnv 中，`PathProgressTracker` 直接使用 QPMI 的 `eval(u)` 和 `derivative(u)` 进行窗口内最近点搜索，不再依赖 `get_closest_u`。

---

## Controllers（控制器工具）

提供 PID 和 LOS 控制器实现。

```python
from gym_ocean.utils.controllers import PIDController, LOSController

# PID 控制器
pid = PIDController(Kp=1.0, Ki=0.1, Kd=0.05)
output = pid.compute(error, dt)

# LOS 导向控制器
los = LOSController(lookahead=5.0)
heading_cmd = los.compute(position, path)
```

---

## GeomUtils（几何工具）

常用的几何计算函数。

```python
from gym_ocean.utils.geomutils import (
    rotation_matrix,      # 旋转矩阵
    euler_to_quaternion,  # 欧拉角转四元数
    quaternion_to_euler,  # 四元数转欧拉角
    wrap_angle,           # 角度归一化到 [-π, π]
    distance_3d,          # 3D 距离
    cross_track_error,    # 横向偏差
)
```

### 常用函数

```python
# 角度归一化
angle = wrap_angle(3.5)  # -> -2.78...

# 旋转矩阵
R = rotation_matrix(roll, pitch, yaw)

# 横向偏差计算
cte = cross_track_error(position, path_start, path_end)
```

---

## EnergyAnalysis（能量分析）

AUV 能量消耗分析工具。

```python
from gym_ocean.utils.energy_analysis import EnergyAnalyzer

analyzer = EnergyAnalyzer(vehicle_config)

# 计算推进能耗
propulsion_power = analyzer.compute_propulsion_power(thrust, speed)

# 估算续航
endurance = analyzer.estimate_endurance(
    battery_capacity=1000,  # Wh
    cruise_speed=1.5,       # m/s
)
```

### 能量模型

```python
# 推进功率
P_prop = T * v / η_prop  # 推力 × 速度 / 效率

# 阻力功率
P_drag = 0.5 * ρ * C_d * A * v³

# 总功率
P_total = P_prop + P_hotel  # 推进 + 旅馆负载
```

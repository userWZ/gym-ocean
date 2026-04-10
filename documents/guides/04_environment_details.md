---
title: 环境详情指南
version: 2.0.0
created: 2025-12-17
updated: 2026-04-08
author: Gym-Ocean Team
status: published
---

# 环境详情指南 (Environment Details)

本指南详细介绍了 Gym-Ocean 的物理环境模拟，包括洋流模型、障碍物生成和地形系统。

> **职责划分**：`environment/` 模块负责物理世界（洋流 + 地形），障碍物属于任务层，位于 `envs/components/`。

## 1. 洋流系统 (Ocean Currents)

洋流模块位于 `environment/current/`，采用多尺度洋流模型。总流速 $\mathbf{V}_{total}$ 由三部分组成：

$$ \mathbf{V}_{total} = \mathbf{V}_{mean} + \mathbf{V}_{eddy} + \mathbf{V}_{turb} $$

核心类为 `Current`，通过预设或编程式创建：

```python
from gym_ocean.environment.current import Current

current = Current.from_preset('moderate', bounds=bounds)
current = Current.from_difficulty(0.5, bounds=bounds)  # 难度插值
```

### 1.1 平均流 (Mean Current)

组件：`current/components/mean_current.py` → `MeanCurrent`

- **描述**: 大尺度的背景流，通常由潮汐或地转流引起。
- **模型**:
    - 水平分量：随深度衰减。
    - 垂直分量：通常较小或为零。
    - 时间变化：可包含潮汐振荡成分和 O-U 随机波动。
- **配置**: 可设置流速大小、方向、潮汐幅度和周期。

### 1.2 中尺度涡旋 (Mesoscale Eddies)

组件：`current/components/eddy_field.py` → `EddyField`

- **描述**: 模拟海洋中的涡旋结构。
- **模型**: 支持 Rankine、Lamb-Oseen 和 Gaussian 涡旋模型。
- **特性**:
    - 具有特定的中心位置、半径和强度。
    - 随时间缓慢漂移。
- **约束生成**: `EddyGenerator` 确保涡旋不与障碍物重叠、不在 AUV 初始位置附近、涡旋之间保持间距。

### 1.3 小尺度湍流 (Turbulence)

组件：`current/components/turbulence.py` → `Turbulence`

- **描述**: 快速变化的随机扰动。
- **模型**: 基于 Ornstein-Uhlenbeck 过程。
- **公式**: $\dot{\mathbf{v}} = -\beta \mathbf{v} + \sigma \mathbf{w}$
    - $\beta$: 相关时间常数的倒数。
    - $\sigma$: 噪声强度。
    - $\mathbf{w}$: 白噪声。

### 1.4 洋流预设

| 预设 | 基础流速 | 湍流 | 涡旋 |
|------|----------|------|------|
| `calm` | 微弱 | 低 | 无 |
| `moderate` | 中等 | 中 | 可选 |
| `rough` | 强 | 高 | 有 |
| `rough_dynamic` | 强 + 时变 | 高 | 有 |
| `eddy_rich` | 中等 | 中 | 密集 |
| `extreme_eddy` | 强 | 高 | 极端 |

## 2. 障碍物系统 (Obstacles)

障碍物模块位于 `envs/components/obstacles.py` 和 `envs/components/obstacle_generator.py`。任务 `reset()` 时，子环境先准备路径/航点/目标等场景信息，再由 `BaseAUVEnv.reset()` 统一调用生成，避免各子环境重复维护初始化顺序。

```python
from gym_ocean.envs.components import ObstacleGenerator, Obstacle, MovingObstacle
```

### 2.1 障碍物类型

| 类 | 说明 |
|----|------|
| `Obstacle` | 静态球形障碍物 |
| `MovingObstacle` | 动态障碍物，继承自 `Obstacle` |

### 2.2 运动模式 (MovementPattern)

| 模式 | 说明 |
|------|------|
| `STATIC` | 静态 |
| `LINEAR` | 直线运动（船只） |
| `CIRCULAR` | 圆周运动 |
| `RANDOM_WALK` | 随机游走（鱼群） |
| `OSCILLATING` | 振荡运动 |
| `CURRENT_DRIFT` | 随洋流漂移（漂浮物） |
| `WAYPOINT_PATH` | 沿航点路径运动 |

### 2.3 生成策略

`ObstacleGenerator` 根据 `ObstacleConfig` 生成障碍物列表：

- **放置策略**: `on_path`（路径沿线）、`around_goal`（目标附近）、`random`（随机分布）
- **预设**: `none`, `sparse` (5-8), `dense` (15-20), `very_dense` (30+)
- **约束**: 不与起点/目标重叠、障碍物间最小间距、不穿透地形

### 2.4 工厂函数

```python
from gym_ocean.envs.components import create_obstacles_on_path, create_random_obstacles

obstacles = create_obstacles_on_path(path, n=10, radius_range=(1, 3))
obstacles = create_random_obstacles(bounds, n=15, terrain=terrain)
```

## 3. 地形系统 (Terrain)

地形模块位于 `environment/terrain/`，用于 `TerrainFollowing` 任务或作为海底边界。

核心类为 `Terrain`（`terrain/terrain.py`），提供地形数据存储和查询接口。

```python
from gym_ocean.environment.terrain import Terrain

terrain = Terrain.generate_flat(bounds, base_depth=-50.0)
terrain = Terrain.generate_slope(bounds, shallow_z=-20, deep_z=-80)
terrain = Terrain.from_gebco(lon_bounds, lat_bounds)
```

### 3.1 生成方法

| 方法 | 说明 |
|------|------|
| `Terrain.generate_flat()` | 平坦海底 |
| `Terrain.generate_slope()` | 斜坡地形 |
| `Terrain.from_gebco()` | GEBCO 真实海底数据 |
| `Terrain.from_csv()` / `from_netcdf()` / `from_geotiff()` | 外部数据加载 |
| `TerrainGenerator` (Builder) | 叠加海底山、峡谷、海脊、岩石等特征 |
| `TerrainPreset.from_config()` | 从配置预设自动创建 |

### 3.2 地形查询接口

| 方法 | 说明 |
|------|------|
| `get_seafloor_z(x, y)` | 获取海底 z 坐标（负值） |
| `get_water_depth(x, y)` | 获取水深（正值） |
| `get_clearance(x, y, z)` | 获取离地高度 |
| `is_above_seafloor(x, y, z)` | 是否在海底之上 |
| `get_safe_depth_range(x, y)` | 获取安全深度范围 |

### 3.3 碰撞检测

地形被建模为高度场 $z = h(x, y)$。碰撞检测通过 `CollisionDetector` 统一处理：
- 使用 `vehicle.config.safety_radius` 作为碰撞阈值
- 检查 AUV 深度与 `terrain.get_seafloor_z(x, y)` 的间隙

## 4. 环境生成流程

`EnvironsGenerator` 协调地形和洋流的生成：

```python
from gym_ocean.environment import EnvironsGenerator

generator = EnvironsGenerator()
world = generator.generate(environs_config)

terrain = world.terrain   # Terrain 对象
current = world.current   # Current 对象
bounds = world.bounds      # BoundsConfig 对象
```

生成顺序：先地形 → 后洋流（涡旋深度范围依赖地形数据）。

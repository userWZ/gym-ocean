---
title: 环境生成模块
version: 2.0.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 环境生成模块

`environment/` 模块负责生成仿真世界的物理环境元素：地形和洋流。

> **职责边界**：`environment/` 只负责物理世界（地形 + 洋流），障碍物属于任务层，已迁移至 `envs/components/`。

## 模块结构

```
environment/
├── __init__.py              # 统一导出
├── environs_generator.py    # EnvironsGenerator, GeneratedWorld
├── terrain/                 # 地形生成
│   ├── terrain.py           # Terrain 核心模型
│   ├── generator.py         # TerrainGenerator (Builder)
│   ├── preset.py            # TerrainPreset（预设 + 工厂）
│   ├── gebco_manager.py     # GEBCO 数据加载
│   └── gebco_regions.py     # GEBCO 区域采样
└── current/                 # 洋流模拟
    ├── current.py           # Current, CurrentConfig
    ├── generator.py         # EddyGenerator（涡旋约束生成）
    ├── preset.py            # CurrentPreset, CURRENT_PRESETS
    └── components/          # 洋流组件
        ├── mean_current.py  # MeanCurrent（大尺度背景流 + 潮汐）
        ├── eddy_field.py    # EddyField（中尺度涡旋场）
        └── turbulence.py    # Turbulence（O-U 湍流）
```

---

## EnvironsGenerator（统一入口）

组合生成完整的物理环境。

```python
from gym_ocean.environment import EnvironsGenerator, GeneratedWorld

generator = EnvironsGenerator()
world: GeneratedWorld = generator.generate(environs_config)

terrain = world.terrain   # Terrain 对象
current = world.current   # Current 对象
bounds = world.bounds      # BoundsConfig 对象
```

生成顺序：先地形 → 后洋流（涡旋深度依赖地形）。

---

## Terrain（地形模块）

### Terrain 核心模型

海底地形数据与查询接口。

```python
from gym_ocean.environment.terrain import Terrain

terrain = Terrain.generate_flat(bounds, base_depth=-50.0)
terrain = Terrain.generate_slope(bounds, shallow_z=-20.0, deep_z=-80.0)
terrain = Terrain.from_gebco(lon_bounds, lat_bounds)
```

#### 查询接口

| 方法 | 说明 |
|------|------|
| `get_seafloor_z(x, y)` | 获取海底 z 坐标 |
| `get_water_depth(x, y)` | 获取水深 |
| `get_clearance(x, y, z)` | 获取离地高度 |
| `is_above_seafloor(x, y, z)` | 是否在海底之上 |
| `get_safe_depth_range(x, y)` | 获取安全深度范围 |

#### 数据加载

| 方法 | 来源 |
|------|------|
| `generate_flat()` | 生成平坦地形 |
| `generate_slope()` | 生成斜坡地形 |
| `from_file()` | 从文件加载 |
| `from_csv()` | CSV 格式 |
| `from_netcdf()` | NetCDF 格式 |
| `from_geotiff()` | GeoTIFF 格式 |
| `from_gebco()` | GEBCO 全球海底数据 |

### TerrainGenerator（Builder 模式）

```python
from gym_ocean.environment.terrain import Terrain, TerrainGenerator

terrain = Terrain.generate_flat(bounds, base_depth=-50.0)

terrain = (
    TerrainGenerator(terrain)
    .add_seamount(center=(100, 50), height=20, radius=30)
    .add_canyon(start=(0, 100), end=(200, 100), depth=15, width=20)
    .add_ridge(start=(50, 0), end=(50, 200), height=10, width=15)
    .add_noise(amplitude=2.0)
    .build()
)
```

#### 地形特征

| 方法 | 说明 | 参数 |
|------|------|------|
| `add_seamount()` | 海底山丘 | center, height, radius, shape |
| `add_canyon()` | 海沟 | start, end, depth, width |
| `add_ridge()` | 海脊 | start, end, height, width |
| `add_continental_shelf()` | 大陆架 | position, transition_width |
| `add_rocks()` | 岩石群 | n_rocks, height_range, radius_range |
| `add_rock_field()` | 岩石区域 | center, field_radius, n_rocks |
| `add_noise()` | 随机噪声 | amplitude, smoothness |
| `add_fractal()` | 分形噪声 | scale, octaves, persistence |
| `from_features()` | 从特征列表直接生成 | features (list) |

### TerrainPreset（地形预设）

```python
from gym_ocean.environment.terrain.preset import TerrainPreset

terrain = TerrainPreset.from_config(terrain_config, bounds)
```

#### 预设列表

| 预设字符串 | 内部方法 | 说明 |
|------------|----------|------|
| `flat` | `_create_flat` | 平坦海底 |
| `slope` | `_create_slope` | 斜坡地形 |
| `seamount` | `seamount_chain()` | 海底山脉 |
| `canyon` | `submarine_canyon()` | 海底峡谷 |
| `ridge` | `mid_ocean_ridge()` | 大洋中脊 |
| `coastal` | `coastal_waters()` | 沿岸地形 |
| `abyssal` | `abyssal_plain()` | 深海平原 |
| `complex` / `hills` | `complex()` | 复杂地形 |
| `rocky` | `_create_rocky` | 岩石地形 |
| `custom` | `from_features()` | 自定义特征组合 |

---

## Current（洋流模块）

多尺度洋流模型：`V_total = V_mean + V_eddy + V_turbulence`

### Current 核心模型

```python
from gym_ocean.environment.current import Current, CurrentConfig

current = Current(config)
current = Current.from_preset('moderate', bounds=bounds)
current = Current.from_difficulty(0.5, bounds=bounds)
```

#### 仿真接口

| 方法 | 说明 |
|------|------|
| `reset()` | 重置洋流状态 |
| `simulate_step(dt)` | 推进仿真一步 |
| `get_velocity(position, time)` | 获取指定位置洋流速度 (NED) |
| `__call__(vehicle_state)` | 获取体坐标帧洋流速度 |
| `is_safe_from_eddies(position)` | 检查是否远离涡旋 |

### 洋流组件

#### MeanCurrent（大尺度背景流）

包含基础均流、潮汐变化和 O-U 随机波动。

```python
from gym_ocean.environment.current.components import MeanCurrent, MeanCurrentConfig

config = MeanCurrentConfig(
    base_velocity=[0.3, 0.1, 0.0],
    tidal_amplitude=0.1,
    tidal_period=12.42 * 3600,
)
mean = MeanCurrent(config)
```

#### EddyField（中尺度涡旋场）

支持 Rankine、Lamb-Oseen、Gaussian 涡旋模型。

```python
from gym_ocean.environment.current.components import EddyField, EddyConfig, EddyFieldConfig

eddy = EddyConfig(center=[50, 50], radius=20.0, strength=0.5, rotation='ccw')
field = EddyField(EddyFieldConfig(eddies=[eddy]))
```

#### Turbulence（小尺度湍流）

基于 Ornstein-Uhlenbeck 过程。

```python
from gym_ocean.environment.current.components import Turbulence, TurbulenceConfig

turb = Turbulence(TurbulenceConfig(sigma=[0.05, 0.05, 0.02]))
```

### EddyGenerator（涡旋约束生成）

在满足边界、障碍物和涡旋间距约束下生成涡旋。

```python
from gym_ocean.environment.current.generator import EddyGenerator

eddies = EddyGenerator.generate_constrained(
    n_eddies=3,
    bounds=bounds,
    obstacles=obstacles,
    min_distance=20.0,
)
```

### 洋流预设

| 预设 | 说明 |
|------|------|
| `calm` | 静水 / 微弱洋流 |
| `moderate` | 中等洋流 + 可选涡旋 |
| `rough` | 强洋流 + 高湍流 |
| `rough_dynamic` | 强洋流 + 时变 |
| `eddy_rich` | 涡旋密集 |
| `extreme_eddy` | 极端涡旋 |

```python
from gym_ocean.environment.current.preset import get_preset, CURRENT_PRESETS

config = get_preset('moderate')
current = CurrentPreset.from_config(environs_config, bounds, terrain)
```

还支持难度插值创建：

```python
current = Current.from_difficulty(0.7, bounds=bounds)
```

---

## 依赖关系

```
EnvironsConfig (config/_core/environs_config.py)
        │
        ▼
EnvironsGenerator.generate()
     ┌──┴──┐
     ▼     ▼
TerrainPreset.from_config()   CurrentPreset.from_config()
     │                              │
     ▼                              ▼
TerrainGenerator / Terrain    EddyGenerator → Current
     │                              │
     ▼                              ▼
  Terrain                        Current
        \                        /
         \                      /
          ▼                    ▼
          GeneratedWorld {terrain, current, bounds}
```

### 在 BaseAUVEnv 中的使用

```python
# reset() 中
self._environs = self._environs_generator.generate(self._environs_config)
self.terrain = self._environs.terrain
self.current = self._environs.current
self.bounds = self._environs.bounds

# step() 中
self.current.simulate_step(dt)
current_velocity = self.current(self.vehicle.state)
```

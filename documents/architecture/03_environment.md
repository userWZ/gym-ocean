---
title: 环境生成模块
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: published
---

# 环境生成模块

`environment/` 模块负责生成仿真世界的物理环境元素：地形、洋流和障碍物。

## 模块结构

```
environment/
├── environs_generator.py  # 环境生成器入口
├── terrain/               # 地形生成
│   ├── seafloor.py        # Terrain 类
│   ├── generator.py       # TerrainGenerator
│   ├── preset_generator.py
│   ├── presets.py         # 地形预设
│   └── gebco_manager.py   # GEBCO 数据
├── ocean/                 # 洋流生成
│   ├── ocean_environment.py
│   ├── generator.py       # OceanGenerator
│   └── components/        # 洋流组件
└── obstacles/             # 障碍物生成
    ├── obstacles.py       # Obstacle 类
    └── generator.py       # ObstacleGenerator
```

---

## TerrainGenerator（地形生成）

使用 Builder 模式生成海底地形特征。

```python
from gym_ocean.environment.terrain import Terrain, TerrainGenerator

# 创建基础地形
terrain = Terrain(bounds, seafloor_z=-50.0)

# 添加地形特征
terrain = (
    TerrainGenerator(terrain)
    .add_seamount(center=(100, 50), height=20, radius=30)
    .add_canyon(start=(0, 100), end=(200, 100), depth=15, width=20)
    .add_ridge(start=(50, 0), end=(50, 200), height=10, width=15)
    .add_noise(amplitude=2.0)
    .build()
)
```

### 地形特征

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

### 地形预设

```python
from gym_ocean.environment.terrain.presets import TERRAIN_PRESETS

# 可用预设
presets = {
    'flat':    '平坦海底',
    'slope':   '斜坡地形',
    'complex': '复杂地形（包含山丘、峡谷）',
    'canyon':  '峡谷地形',
    'reef':    '礁石地形',
}
```

---

## OceanGenerator（洋流生成）

生成海洋环境条件，包括洋流和涡流。

```python
from gym_ocean.environment.ocean import OceanGenerator, OceanEnvironment

generator = OceanGenerator()
ocean = generator.generate(
    config=ocean_config,
    bounds=bounds,
    terrain=terrain,
    obstacles=obstacles,
    initial_auv_pos=start_pos,
)
```

### OceanEnvironment

```python
class OceanEnvironment:
    def get_current_at(self, position, time=0.0) -> np.ndarray:
        """获取指定位置和时间的洋流速度 [u, v, w, p, q, r]"""
        pass
    
    def step(self, dt):
        """推进时间"""
        pass
```

### 洋流预设

| 预设 | 基础流速 | 湍流 | 涡流 |
|------|----------|------|------|
| `calm` | [0.1, 0, 0] | 低 | 无 |
| `moderate` | [0.3, 0.1, 0] | 中 | 可选 |
| `rough` | [0.5, 0.2, 0.1] | 高 | 有 |

### 涡流约束

生成涡流时自动满足以下约束：
- 不与障碍物重叠
- 不在 AUV 初始位置附近
- 涡流之间保持合理间距
- 深度范围与地形配合

---

## ObstacleGenerator（障碍物生成）

生成动态和静态障碍物。

```python
from gym_ocean.environment.obstacles import ObstacleGenerator

generator = ObstacleGenerator()
obstacles = generator.generate(
    config=obstacle_config,
    path=path,
    waypoints=waypoints,
    bounds=bounds,
    terrain=terrain,
)
```

### 障碍物类型

```python
class MovementPattern(Enum):
    STATIC = "static"           # 静态（不推荐，用地形代替）
    RANDOM_WALK = "random_walk" # 随机游走（鱼群）
    LINEAR = "linear"           # 直线运动（船只）
    CURRENT_DRIFT = "current_drift"  # 洋流漂移（漂浮物）
```

### 障碍物预设

| 预设 | 数量 | 移动 | 说明 |
|------|------|------|------|
| `none` | 0 | - | 无障碍物 |
| `sparse` | 5-8 | 是 | 稀疏障碍物 |
| `dense` | 15-20 | 是 | 密集障碍物 |
| `very_dense` | 30+ | 是 | 非常密集 |

### 障碍物约束

生成时自动满足：
- 不与路径起终点重叠
- 不穿透地形
- 障碍物之间保持间距
- 移动障碍物在边界内运动

---

## EnvironsGenerator（统一入口）

组合生成完整环境。

```python
from gym_ocean.environment import EnvironsGenerator

generator = EnvironsGenerator()
environs = generator.generate(
    environs_config=environs_config,
    task_config=task_config,
    initial_auv_pos=start_pos,
)

# 访问生成结果
terrain = environs['terrain']
ocean = environs['ocean']
obstacles = environs['obstacles']
path = environs['path']
bounds = environs['bounds']
```

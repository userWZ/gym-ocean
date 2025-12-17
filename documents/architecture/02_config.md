---
title: 配置系统
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: published
---

# 配置系统

gym-ocean 采用三层配置系统，将不同职责的配置分离管理。

## 配置层次

| 配置类 | 职责 | 文件 |
|--------|------|------|
| `Config` | 仿真运行参数 | `config.py` |
| `EnvironsConfig` | 海洋环境（地形、洋流） | `environs_config.py` |
| `TaskConfig` | 任务元素（路径、障碍物） | `task_config.py` |

```
┌─────────────────────────────────────────────────┐
│                    Config                        │
│  ├── 仿真: step_size, max_steps                 │
│  ├── 载具: vehicle_type, thrust_mode            │
│  ├── 传感器: sonar (SonarConfig)                │
│  ├── world: EnvironsConfig                       │
│  └── task_config: TaskConfig                     │
└─────────────────────────────────────────────────┘
```

---

## Config（主配置）

顶层配置类，包含环境运行参数。

```python
from gym_ocean.config import Config, SonarConfig

# 默认配置
config = Config()

# 自定义配置
config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    step_size=0.1,
    max_steps=4000,
    energy_enabled=True,
    observe_current=True,
    sonar=SonarConfig(horizontal_beams=15, range=25.0),
)

# 从 YAML 加载
config = Config.from_yaml('path_following/curriculum/beginner')
```

### 主要字段

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `task` | str | `'path_following'` | 任务类型 |
| `thrust_mode` | str | `'manual'` | 推力模式 (`manual`/`auto`) |
| `vehicle_type` | str | `'ntnu'` | 载具类型 |
| `step_size` | float | `0.1` | 仿真步长 (s) |
| `max_steps` | int | `4000` | 最大步数 |
| `min_reward` | float | `-1000.0` | 最小累积奖励 |
| `observe_current` | bool | `True` | 观测洋流 |
| `energy_enabled` | bool | `True` | 能量监控 |
| `rewards` | list | 见下文 | 奖励组件 |
| `reward_weights` | dict | `{}` | 奖励权重覆盖 |

**默认奖励组件**:
```python
['tracking', 'obstacle_avoidance', 'roll_stability', 
 'rudder_usage', 'elevator_usage', 'energy']
```

### SonarConfig

```python
@dataclass
class SonarConfig:
    horizontal_beams: int = 15
    vertical_beams: int = 15
    horizontal_span: float = 140.0  # 度
    vertical_span: float = 140.0
    range: float = 25.0             # 米
    frequency: float = 1.0          # Hz
    mode: str = 'raw'
    downsample: bool = False
    downsampled_size: List[int] = [8, 8]
```

---

## EnvironsConfig（海洋环境）

管理地形、洋流和边界配置。

```python
from gym_ocean.config import EnvironsConfig, OceanConfig, TerrainConfig

# 使用预设字符串
world = EnvironsConfig.create(ocean='moderate', terrain='slope')

# 使用配置对象
world = EnvironsConfig.create(
    ocean=OceanConfig(preset='rough', enable_waves=True),
    terrain=TerrainConfig(preset='complex', seafloor_z=-80.0),
)

# 使用预定义配置
from gym_ocean.config import get_environs_preset
world = get_environs_preset('moderate_slope')
```

### OceanConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'calm'` | 预设: `calm`, `moderate`, `rough` |
| `current_velocity` | list | `None` | 自定义洋流 [u, v, w] m/s |
| `enable_waves` | bool | `False` | 启用波浪 |
| `time_varying` | bool | `False` | 时变洋流 |

### TerrainConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'flat'` | 预设: `flat`, `slope`, `complex` |
| `seafloor_z` | float | `-50.0` | 海底深度 (m) |
| `data_source` | str | `None` | GEBCO 数据源 |

### 预定义世界配置

```python
ENVIRONS_PRESETS = {
    'calm_flat': EnvironsConfig.create(ocean='calm', terrain='flat'),
    'calm_slope': EnvironsConfig.create(ocean='calm', terrain='slope'),
    'moderate_flat': EnvironsConfig.create(ocean='moderate', terrain='flat'),
    'moderate_slope': EnvironsConfig.create(ocean='moderate', terrain='slope'),
    'rough_complex': EnvironsConfig.create(ocean='rough', terrain='complex'),
}
```

---

## TaskConfig（任务配置）

管理路径、障碍物和导航参数。

```python
from gym_ocean.config import TaskConfig, PathConfig, ObstacleConfig

# 使用便捷方法
task = TaskConfig.for_path_following(
    path_type='random_3d',
    n_waypoints=5,
    obstacles='sparse',
)

task = TaskConfig.for_hover(position=[0, 0, -15])

# 详细配置
task = TaskConfig(
    path=PathConfig(type='random_3d', n_waypoints=8),
    obstacles=ObstacleConfig(preset='dense', moving=True),
    lookahead_distance=5.0,
    cruise_speed=2.0,
)
```

### 导航参数

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `lookahead_distance` | float | `3.0` | 前视距离 (m) |
| `cruise_speed` | float | `1.5` | 巡航速度 (m/s) |
| `waypoint_acceptance` | float | `1.0` | 航点接受半径 (m) |

### PathConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `type` | str | `'random_3d'` | 路径类型 |
| `n_waypoints` | int | `5` | 航点数 |
| `waypoints` | list | `None` | 自定义航点 |
| `depth_range` | tuple | `(-5, -30)` | 深度范围 |
| `terrain_following` | bool | `False` | 地形跟踪 |

**路径类型**: `straight`, `curved`, `random_3d`, `waypoints`, `terrain_following`, `none`

### ObstacleConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'none'` | 预设: `none`, `sparse`, `dense`, `very_dense` |
| `count` | int | `None` | 障碍物数量 |
| `moving` | bool | `True` | 是否移动 |
| `moving_ratio` | float | `1.0` | 移动比例 |
| `max_speed` | float | `1.0` | 最大速度 |

---

## YAML 配置

配置文件采用扁平化格式：

```yaml
task: path_following
thrust_mode: auto
vehicle_type: ntnu

# 仿真参数
step_size: 0.1
max_steps: 4000

# 观测与能量
observe_current: true
energy_enabled: true

# 声纳配置
sonar:
  horizontal_beams: 15
  range: 25.0

# 海洋环境
world:
  ocean:
    preset: moderate
  terrain:
    preset: slope

# 任务配置
task_config:
  path:
    type: random_3d
    n_waypoints: 5
  obstacles:
    preset: sparse
  lookahead_distance: 5.0
  cruise_speed: 2.0
```

### 配置目录结构

```
config/
├── defaults.yaml              # 全局默认
├── path_following/
│   ├── default.yaml           # 任务默认
│   ├── curriculum/            # 课程学习预设
│   │   ├── beginner.yaml
│   │   ├── intermediate.yaml
│   │   └── ...
│   ├── benchmarks/            # 基准测试
│   └── safe_rl/               # 安全强化学习
├── hover/
├── docking/
└── ...
```

### 配置组合

配置按以下顺序合并（后者覆盖前者）：

1. `defaults.yaml` - 全局默认
2. `{task}/default.yaml` - 任务默认
3. 预设配置 - 如 `curriculum/beginner.yaml`
4. 运行时覆盖 - Python 代码中的参数

```python
from gym_ocean.config import compose_config

# 组合配置
config = compose_config(
    'path_following/curriculum/beginner',
    max_steps=8000,  # 运行时覆盖
)
```

---

## 配置工具函数

```python
from gym_ocean.config import (
    load_config,      # 加载单个配置文件
    compose_config,   # 组合配置
    list_configs,     # 列出所有可用配置
    list_tasks,       # 列出所有任务
)

# 列出可用配置
configs = list_configs()
# ['path_following/default', 'path_following/curriculum/beginner', ...]

# 列出任务
tasks = list_tasks()
# ['path_following', 'hover', 'docking', ...]
```

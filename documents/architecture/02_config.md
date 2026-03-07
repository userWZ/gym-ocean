---
title: 配置系统
version: 2.1.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 配置系统

gym-ocean 采用分层配置系统，实现集中在 `config/_core/` 子目录，通过 `config/__init__.py` 统一导出。

## 模块结构

```
config/
├── __init__.py              # 统一导出所有配置类和工具函数
├── _core/                   # 配置实现
│   ├── __init__.py
│   ├── config.py            # Config, FLSConfig
│   ├── environs_config.py   # EnvironsConfig, CurrentConfig, TerrainConfig, BoundsConfig
│   ├── task_config.py       # BaseTaskConfig 及各任务子类, TASK_CONFIG_REGISTRY
│   └── loader.py            # YAML 加载与组合 (compose_config, load_config, ...)
├── defaults.yaml            # 全局默认
├── path_following/          # 路径跟踪任务预设
│   ├── default.yaml
│   ├── curriculum/
│   ├── curriculum_simple/
│   ├── benchmarks/
│   └── safe_rl/
├── hover/
├── docking/
├── trajectory_tracking/
├── terrain_following/
├── data_collection/
├── tidal_nav/
└── residual_rl/             # 残差 RL 预设
```

---

## 配置层次

| 配置类 | 职责 | 文件 |
|--------|------|------|
| `Config` | 仿真运行参数（顶层） | `_core/config.py` |
| `EnvironsConfig` | 物理环境（洋流、地形、边界） | `_core/environs_config.py` |
| `BaseTaskConfig` | 任务参数基类 | `_core/task_config.py` |
| 各 `*TaskConfig` | 任务特定参数 | `_core/task_config.py` |

```
┌─────────────────────────────────────────────────┐
│                    Config                        │
│  ├── 仿真: step_size, max_steps                 │
│  ├── 载具: vehicle_type, thrust_mode            │
│  ├── 传感器: fls (FLSConfig)                    │
│  ├── env: EnvironsConfig                         │
│  │   ├── current: CurrentConfig                  │
│  │   ├── terrain: TerrainConfig                  │
│  │   └── bounds: BoundsConfig                    │
│  └── task_config: BaseTaskConfig (多态)          │
│      └── PathFollowingTaskConfig / HoverTaskConfig / ...
└─────────────────────────────────────────────────┘
```

---

## Config（主配置）

顶层配置类，包含环境运行参数。

```python
from gym_ocean.config import Config, FLSConfig

config = Config()

config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    step_size=0.1,
    max_steps=4000,
    energy_enabled=True,
    observe_current=True,
    fls=FLSConfig(n_beams_h=5, n_beams_v=5, max_range=50.0),
)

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

### FLSConfig（Forward-Looking Sonar）

```python
@dataclass
class FLSConfig:
    n_beams_h: int = 5            # 水平波束数
    n_beams_v: int = 5            # 垂直波束数
    h_fov: float = 120.0          # 水平视场角 (度)
    v_fov_min: float = -45.0      # 垂直视场下界 (度，负值为向下)
    v_fov_max: float = 10.0       # 垂直视场上界 (度)
    max_range: float = 50.0       # 最大探测距离 (米)
    min_range: float = 0.5        # 最小探测距离 (米)
    noise_std: float = 0.0        # 高斯距离噪声标准差
    n_ray_samples: int = 50       # 射线步进采样数（地形检测）
    preset: Optional[str] = None  # 预设名称

    @property
    def n_beams(self) -> int:
        return self.n_beams_h * self.n_beams_v
```

FLS 提供三种预设配置（通过 `ForwardLookingSonar` 类的工厂方法）：

| 预设 | 波束 | 用途 |
|------|------|------|
| `terrain_profile` | 18 (6×3) | 地形跟随，向下偏斜 |
| `obstacle_avoidance` | 24 (6×4) | 避障，宽水平视场 |
| `combined` | 30 (6×5) | 同时覆盖地形和障碍物 |

---

## EnvironsConfig（物理环境）

管理洋流、地形和边界配置。

```python
from gym_ocean.config import EnvironsConfig, CurrentConfig, TerrainConfig

# 使用预设字符串
env = EnvironsConfig.create(current='moderate', terrain='slope')

# 使用配置对象
env = EnvironsConfig.create(
    current=CurrentConfig(preset='rough', enable_waves=True),
    terrain=TerrainConfig(preset='complex', base_depth=-80.0),
)
```

> 兼容处理：`create()` 和 `from_dict()` 中 `ocean` 参数会自动映射为 `current`。

### CurrentConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'calm'` | 预设: `calm`, `moderate`, `rough`, `rough_dynamic`, `eddy_rich`, `extreme_eddy` |
| `current_velocity` | list | `None` | 自定义洋流 [u, v, w] m/s |
| `enable_waves` | bool | `False` | 启用波浪 |
| `time_varying` | bool | `False` | 时变洋流 |
| `variation_period` | float | - | 变化周期 |
| `variation_amplitude` | float | - | 变化幅度 |
| `mean_current` | dict | `None` | MeanCurrent 详细配置 |
| `eddy_field` | dict | `None` | EddyField 详细配置 |
| `turbulence` | dict | `None` | Turbulence 详细配置 |

### TerrainConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'flat'` | 预设: `flat`, `slope`, `seamount`, `canyon`, `ridge`, `coastal`, `abyssal`, `complex`, `rocky` |
| `base_depth` | float | `-50.0` | 基准深度 (m) |
| `features` | list | `None` | 地形特征列表 |
| `rock_features` | dict | `None` | 岩石特征配置 |
| `data_source` | str | `None` | GEBCO 数据源 |
| `resolution` | float | - | 分辨率 |
| `noise_amplitude` | float | - | 噪声幅度 |

> 兼容处理：`seafloor_z` 字段会自动映射为 `base_depth`。

### BoundsConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `x_min/x_max` | float | `-100/300` | X 范围 |
| `y_min/y_max` | float | `-100/100` | Y 范围 |
| `z_min/z_max` | float | `-80/0` | Z 范围 |
| `surface_margin` | float | `2.0` | 水面安全距离 |
| `seafloor_margin` | float | `3.0` | 海底安全距离 |

```python
bounds = BoundsConfig.from_dict({'x': [-100, 300], 'y': [-100, 100], 'z': [-80, 0]})
```

---

## BaseTaskConfig 与任务子类

任务配置采用注册表模式，每种任务有对应的配置子类。

```python
from gym_ocean.config import (
    BaseTaskConfig, PathConfig, ObstacleConfig,
    PathFollowingTaskConfig, HoverTaskConfig,
    resolve_task_config,
)
```

### 任务配置注册表

| 任务 | 配置类 | 特有字段 |
|------|--------|----------|
| `path_following` | `PathFollowingTaskConfig` | `path`, `lookahead_distance`, `waypoint_acceptance`, `max_cross_track_error` |
| `hover` | `HoverTaskConfig` | `spawn_center`, `spawn_radius`, `position_tolerance`, `hold_duration` |
| `docking` | `DockingTaskConfig` | `docking_position`, `alignment_threshold`, `max_distance` |
| `trajectory_tracking` | `TrajectoryTrackingTaskConfig` | `trajectory`, `lookahead_distance`, `max_position_error` |
| `terrain_following` | `TerrainFollowingTaskConfig` | `path`, `clearance_range`, `y_amplitude`, `randomness` |
| `data_collection` | `DataCollectionTaskConfig` | `n_nodes`, `max_collections`, `collection_radius` |
| `tidal_nav` | `TidalNavTaskConfig` | `goal_threshold`, `max_goal_distance`, `spawn_distance_range` |

### 公共字段（BaseTaskConfig）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `obstacles` | ObstacleConfig | - | 障碍物配置 |
| `seed` | int | `None` | 随机种子 |
| `cruise_speed` | float | `1.5` | 巡航速度 (m/s) |
| `max_roll` | float | - | 最大横滚角 |
| `max_pitch` | float | - | 最大俯仰角 |

### PathConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `type` | str | `'random_3d'` | 路径类型 |
| `n_waypoints` | int | `5` | 航点数 |
| `waypoints` | list | `None` | 自定义航点 |
| `depth_range` | tuple | `(-5, -30)` | 深度范围 |
| `spread` | float | - | 航点分布范围 |

**路径类型**: `straight`, `curved`, `random_3d`, `waypoints`, `terrain_following`, `none`

### ObstacleConfig

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'none'` | 预设: `none`, `sparse`, `dense`, `very_dense` |
| `count` | int | `None` | 障碍物数量 |
| `placement` | str | - | 放置策略: `on_path`, `around_goal`, `random` |
| `moving` | bool | `True` | 是否移动 |
| `moving_ratio` | float | `1.0` | 移动比例 |
| `max_speed` | float | `1.0` | 最大速度 |
| `current_coupling` | float | - | 洋流耦合系数 |

### 任务配置解析

```python
from gym_ocean.config import resolve_task_config

task_config = resolve_task_config('path_following', task_config_dict)
```

`resolve_task_config(task, data)` 通过 `TASK_CONFIG_REGISTRY` 将任务名映射到对应的 `*TaskConfig` 类，并调用其 `from_dict()` 方法。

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

# FLS（前视声纳）配置
fls:
  n_beams_h: 5
  n_beams_v: 5
  max_range: 50.0

# 物理环境
env:
  current:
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
├── _core/                     # 配置实现（不含 YAML）
├── defaults.yaml              # 全局默认
├── path_following/
│   ├── default.yaml           # 任务默认
│   ├── curriculum/            # 课程学习预设
│   │   ├── beginner.yaml
│   │   ├── intermediate.yaml
│   │   └── ...
│   ├── curriculum_simple/     # 简化课程预设
│   ├── benchmarks/            # 基准测试
│   └── safe_rl/               # 安全强化学习
├── hover/
├── docking/
├── terrain_following/
├── trajectory_tracking/
├── data_collection/
├── tidal_nav/
└── residual_rl/               # 残差 RL 预设
```

### 配置组合

配置按以下顺序合并（后者覆盖前者）：

1. `defaults.yaml` - 全局默认
2. `{task}/default.yaml` - 任务默认
3. 预设配置 - 如 `curriculum/beginner.yaml`
4. 运行时覆盖 - Python 代码中的参数

```python
from gym_ocean.config import compose_config

config = compose_config(
    'path_following/curriculum/beginner',
    max_steps=8000,
)
```

任务名可从预设路径自动推断（`path_following/curriculum/beginner` → `path_following`）。

---

## 配置工具函数

```python
from gym_ocean.config import (
    load_config,      # 加载单个配置文件
    compose_config,   # 组合配置（defaults → task → preset → overrides）
    list_configs,     # 列出所有可用配置
    list_tasks,       # 列出所有任务
    get_default_config,  # 获取 defaults.yaml
)

configs = list_configs()
# ['path_following/default', 'path_following/curriculum/beginner', ...]

tasks = list_tasks()
# ['path_following', 'hover', 'docking', ...]
```

---

## 兼容性映射

配置系统内置了旧字段名到新字段名的自动映射：

| 旧字段 | 新字段 | 位置 |
|--------|--------|------|
| `env.ocean` | `env.current` | EnvironsConfig |
| `terrain.seafloor_z` | `terrain.base_depth` | TerrainConfig |
| `world` | `env` | Config |

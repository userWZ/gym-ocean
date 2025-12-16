# 配置系统架构

本文档描述 gym_ocean 配置系统的最新架构设计，包含三个核心配置类及其职责划分。

## 概述

配置系统采用**职责分离**设计，将配置分为三个独立的层次：

| 配置类 | 职责 | 文件位置 |
|--------|------|----------|
| `Config` | 环境运行参数（仿真、载具、传感器、能量） | `config/env_config.py` |
| `EnvironsConfig` | 海洋环境（地形、洋流、边界） | `config/environs_config.py` |
| `TaskConfig` | 任务元素（路径、障碍物、导航参数） | `config/task_config.py` |

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Config（顶层）                            │
│  ├── 仿真参数: step_size, max_steps, min_reward                      │
│  ├── 载具配置: vehicle_type, auto_thrust                             │
│  ├── 观测配置: observe_current                                       │
│  ├── 能量监控: energy_enabled, energy_penalty_coefficient            │
│  ├── 传感器: sonar (SonarConfig)                                     │
│  ├── world: EnvironsConfig（海洋环境）                                │
│  └── task_config: TaskConfig（任务配置）                              │
└─────────────────────────────────────────────────────────────────────┘
```

## 配置类详解

### 1. Config（环境配置）

`Config` 是顶层配置类，采用**扁平化设计**，将原本分散在多个子配置类中的字段合并到一起。

**文件**: `gym_ocean/config/env_config.py`

```python
from gym_ocean.config import Config, SonarConfig

# 使用默认值创建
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

# 从 YAML 预设加载
config = Config.from_yaml('path_following/curriculum/beginner')
```

#### 字段说明

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `task` | str | `'path_following'` | 任务类型 |
| `thrust_mode` | str | `'manual'` | 推力模式: `'manual'`, `'auto'` |
| `vehicle_type` | str | `'ntnu'` | 载具类型: `'ntnu'`, `'remus100'` |
| `step_size` | float | `0.1` | 仿真步长 (s) |
| `max_steps` | int | `4000` | 最大步数 |
| `min_reward` | float | `-1000.0` | 最小累积奖励（提前截断） |
| `observe_current` | bool | `True` | 是否观测洋流 |
| `energy_enabled` | bool | `True` | 是否启用能量监控 |
| `energy_penalty_coefficient` | float | `0.1` | 能量惩罚系数 |
| `energy_efficiency_coefficient` | float | `0.05` | 能量效率系数 |
| `auto_thrust` | dict | `{'Kp': 2.0, 'Ki': 1.5}` | 自动推力控制器参数 |
| `sonar` | SonarConfig | 默认值 | 声纳传感器配置 |
| `world` | EnvironsConfig | `None` | 海洋环境配置 |
| `task_config` | dict/TaskConfig | `None` | 任务配置 |
| `rewards` | list | 见下文 | 启用的奖励组件 |
| `reward_weights` | dict | `{}` | 奖励权重覆盖 |

**默认奖励组件**:
```python
['tracking', 'obstacle_avoidance', 'roll_stability', 
 'rudder_usage', 'elevator_usage', 'energy']
```

#### SonarConfig（声纳配置）

```python
@dataclass
class SonarConfig:
    horizontal_beams: int = 15      # 水平波束数
    vertical_beams: int = 15        # 垂直波束数
    horizontal_span: float = 140.0  # 水平扫描角度 (度)
    vertical_span: float = 140.0    # 垂直扫描角度 (度)
    range: float = 25.0             # 探测距离 (m)
    frequency: float = 1.0          # 更新频率 (Hz)
    mode: str = 'raw'               # 输出模式
    downsample: bool = False        # 是否下采样
    downsampled_size: List[int] = [8, 8]
```

---

### 2. EnvironsConfig（海洋环境配置）

`EnvironsConfig` 只包含**海洋环境基础元素**：地形、洋流、边界。

**文件**: `gym_ocean/config/environs_config.py`

```python
from gym_ocean.config import EnvironsConfig, OceanConfig, TerrainConfig

# 使用预设字符串
world = EnvironsConfig.create(ocean='moderate', terrain='slope')

# 使用详细配置
world = EnvironsConfig.create(
    ocean=OceanConfig(preset='rough', enable_waves=True),
    terrain=TerrainConfig(preset='complex', seafloor_z=-80.0),
)

# 获取预定义配置
from gym_ocean.config import get_environs_preset
world = get_environs_preset('moderate_slope')
```

#### 子配置类

**OceanConfig（洋流配置）**:
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'calm'` | 预设: `'calm'`, `'moderate'`, `'rough'` |
| `current_velocity` | list | `None` | 自定义洋流 [u, v, w] m/s |
| `enable_waves` | bool | `False` | 是否启用波浪 |
| `time_varying` | bool | `False` | 是否启用时变洋流 |

**TerrainConfig（地形配置）**:
| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `preset` | str | `'flat'` | 预设: `'flat'`, `'slope'`, `'complex'` |
| `seafloor_z` | float | `-50.0` | 海底深度 (m) |
| `data_source` | str | `None` | GEBCO 数据源路径 |

**预定义世界配置**:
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

### 3. TaskConfig（任务配置）

`TaskConfig` 包含所有**任务相关配置**：路径、障碍物、导航参数、任务特定参数。

**文件**: `gym_ocean/config/task_config.py`

```python
from gym_ocean.config import TaskConfig, PathConfig, ObstacleConfig

# 使用便捷方法
task = TaskConfig.for_path_following(
    path_type='random_3d',
    n_waypoints=5,
    obstacles='sparse',
)

task = TaskConfig.for_hover(position=[0, 0, -15])

task = TaskConfig.for_trajectory_tracking(
    waypoints=[[0,0,-10], [100,0,-15], [100,100,-20]],
    duration=120.0,
)

# 详细配置
task = TaskConfig(
    path=PathConfig(type='random_3d', n_waypoints=8),
    obstacles=ObstacleConfig(preset='dense', moving=True),
    lookahead_distance=5.0,
    cruise_speed=2.0,
)
```

#### 导航参数（原 NavigationConfig）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `lookahead_distance` | float | `3.0` | 前视距离 (m) |
| `cruise_speed` | float | `1.5` | 巡航速度 (m/s) |
| `waypoint_acceptance` | float | `1.0` | 航点接受半径 (m) |

#### 任务特定参数

| 参数 | 适用任务 | 默认值 | 说明 |
|------|----------|--------|------|
| `max_cross_track_error` | PathFollowing | `15.0` | 最大横向误差 |
| `goal_threshold` | PathFollowing | `5.0` | 到达目标阈值 |
| `hover_position` | Hover | `None` | 悬停位置 [x, y, z] |
| `position_tolerance` | Hover | `2.0` | 位置容差 |
| `docking_position` | Docking | `None` | 对接站位置 |
| `trajectory_duration` | TrajectoryTracking | `60.0` | 轨迹总时长 |

#### PathConfig（路径配置）

```python
@dataclass
class PathConfig:
    type: str = 'random_3d'  # 路径类型
    n_waypoints: int = 5     # 航点数
    waypoints: list = None   # 自定义航点
    complexity: str = 'medium'  # 复杂度
    depth_range: tuple = (-5, -30)  # 深度范围
    terrain_following: bool = False  # 地形跟踪模式
```

**路径类型**: `'straight'`, `'curved'`, `'random_3d'`, `'waypoints'`, `'terrain_following'`, `'none'`

#### ObstacleConfig（障碍物配置）

```python
@dataclass
class ObstacleConfig:
    preset: str = 'none'  # 预设: 'none', 'sparse', 'dense', 'very_dense'
    count: int = None     # 障碍物数量
    moving: bool = True   # 是否移动
    moving_ratio: float = 1.0  # 移动比例
    max_speed: float = 1.0     # 最大速度
```

---

## 配置数据流

```
┌──────────────────────────────────────────────────────────────────┐
│  配置来源                                                         │
│  ├── YAML 文件 (config/path_following/curriculum/beginner.yaml)  │
│  ├── Python 代码 (Config(...))                                │
│  └── 运行时覆盖 (**kwargs)                                        │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  Config.from_dict() / Config.from_yaml()                   │
│  支持两种输入格式：                                                 │
│  1. 扁平格式: step_size, max_steps 等直接在顶层                    │
│  2. 嵌套格式: simulation: {step_size, ...} 等子块（兼容旧YAML）    │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  Config（规范化配置对象）                                        │
│  ├── 扁平字段: step_size, max_steps, vehicle_type, ...           │
│  ├── world: EnvironsConfig                                          │
│  └── task_config: TaskConfig / dict                              │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  BaseAUVEnv / PathFollowingEnv / HoverEnv / ...                  │
│  直接访问扁平字段: config.step_size, config.energy_enabled        │
└──────────────────────────────────────────────────────────────────┘
```

---

## 使用示例

### 1. 最简用法

```python
import gymnasium as gym

# 使用注册的环境 ID
env = gym.make('Ocean-PathFollowing-v0')
env = gym.make('Ocean-Hover-v0')
env = gym.make('Ocean-beginner-v0')
```

### 2. 从 YAML 预设创建

```python
from gym_ocean import create_env_from_config

# 使用预设
env = create_env_from_config('path_following/curriculum/beginner')
env = create_env_from_config('hover/benchmarks/hover_stability')

# 带运行时覆盖
env = create_env_from_config(
    'path_following/curriculum/intermediate',
    max_steps=6000,
    render_mode='human',
)
```

### 3. 编程式配置

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import Config, EnvironsConfig, TaskConfig

# 完整编程式配置
config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    step_size=0.1,
    max_steps=5000,
    energy_enabled=True,
    world=EnvironsConfig.create(ocean='moderate', terrain='slope'),
    task_config=TaskConfig.for_path_following(
        path_type='random_3d',
        n_waypoints=8,
        obstacles='sparse',
    ),
)

env = PathFollowingEnv(env_config=config, render_mode='human')
```

### 4. 混合配置（YAML + 覆盖）

```python
from gym_ocean.config import Config

# 从 YAML 加载后覆盖
config = Config.from_yaml('path_following/curriculum/beginner')
config = config.merge({
    'max_steps': 8000,
    'energy_enabled': False,
})
```

---

## YAML 配置格式

采用扁平格式，所有参数直接在顶层：

```yaml
task: path_following
thrust_mode: auto
vehicle_type: ntnu

# 仿真参数（直接在顶层）
step_size: 0.1
max_steps: 4000

# 观测与能量
observe_current: true
energy_enabled: true
energy_penalty_coefficient: 0.1

# 自动推力控制器
auto_thrust:
  Kp: 2.0
  Ki: 1.5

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

# 任务配置（包含导航参数）
task_config:
  path:
    type: random_3d
    n_waypoints: 5
  obstacles:
    preset: sparse
  # 导航参数在 task_config 中
  lookahead_distance: 5.0
  cruise_speed: 2.0
  waypoint_acceptance: 5.0
```

---

## 配置类总览

当前配置系统共 **9 个 dataclass**：

| 文件 | 配置类 | 字段数 |
|------|--------|--------|
| `env_config.py` | `Config` | 14 |
| `env_config.py` | `SonarConfig` | 9 |
| `environs_config.py` | `EnvironsConfig` | 4 |
| `environs_config.py` | `OceanConfig` | 11 |
| `environs_config.py` | `TerrainConfig` | 11 |
| `environs_config.py` | `BoundsConfig` | 10 |
| `task_config.py` | `TaskConfig` | 15 |
| `task_config.py` | `PathConfig` | 11 |
| `task_config.py` | `ObstacleConfig` | 11 |

---

## 环境代码中的配置访问

在环境实现中，配置通过 `_env_config` 访问：

```python
class PathFollowingEnv(BaseAUVEnv):
    def __init__(self, env_config=None, **kwargs):
        super().__init__(env_config=env_config, **kwargs)
        
    def _get_observation(self):
        # 扁平化访问 Config 字段
        if self._env_config.observe_current:
            # 添加洋流观测
            pass
        
        if self._env_config.sonar.mode == 'raw':
            # 处理声纳数据
            pass
    
    def _apply_action(self, action):
        # 访问仿真参数
        dt = self._env_config.step_size
        
        # 访问能量配置
        if self._env_config.energy_enabled:
            penalty = self._env_config.energy_penalty_coefficient
            
    def _initialize_navigation(self):
        # 导航参数从 task_config 获取
        lookahead = self._task_config.lookahead_distance
        cruise_speed = self._task_config.cruise_speed
```

---

## 最佳实践

1. **使用预设**: 优先使用 `create_env_from_config()` 加载预定义配置
2. **扁平访问**: 直接使用 `config.step_size` 而非嵌套访问
3. **类型提示**: 在函数签名中使用 `Config` 类型提示
4. **任务分离**: 海洋环境参数放 `EnvironsConfig`，任务参数放 `TaskConfig`
5. **YAML 组合**: 利用 Hydra 风格的配置组合实现配置复用

---

*文档更新: 2025-12-16*

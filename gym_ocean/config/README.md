# gym-ocean 配置系统

gym-ocean 提供了灵活的配置系统，支持 YAML 文件配置和 Python dataclass 配置两种方式。

## 目录结构

```
config/
├── __init__.py              # 配置加载工具和 API
├── env_config.py            # EnvConfig dataclass 定义
├── defaults.yaml            # 全局默认配置
├── README.md                # 本文档
├── path_following/          # 路径跟踪任务
│   └── default.yaml
├── hover/                   # 悬停任务
│   └── default.yaml
├── trajectory_tracking/     # 轨迹跟踪任务
│   └── default.yaml
├── docking/                 # 对接任务
│   └── default.yaml
├── area_coverage/           # 区域覆盖任务
│   └── default.yaml
└── data_collection/         # 数据采集任务
    └── default.yaml
```

## 快速开始

### 方式一：使用 gym_ocean.make()（推荐）

```python
import gym_ocean

# 从 YAML 配置创建环境（会自动选择正确的环境类）
env = gym_ocean.make('path_following/curriculum/beginner')
env = gym_ocean.make('hover/default', render_mode='human')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=2000)
```

### 方式二：使用 Config + 环境类

```python
from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv

# 加载配置
config = Config.from_yaml('path_following/default')

# 带运行时覆盖
config = Config.from_yaml('path_following/default', max_steps=2000)

# 创建环境
env = PathFollowingEnv(env_config=config, render_mode='human')
```

### 方式三：Gymnasium 标准接口

```python
import gymnasium as gym
import gym_ocean

env = gym.make('Ocean-PathFollowing-v0')
env = gym.make('Ocean-Hover-v0')
```

## 配置组合规则

配置按以下顺序合并（后者覆盖前者）：

1. `defaults.yaml` - 全局默认配置
2. `{task}/default.yaml` - 任务默认配置
3. 预设配置文件（如有指定）
4. 运行时覆盖参数

```python
# 示例：组合配置
from gym_ocean.config import compose_config

# 只使用默认配置
config = compose_config()

# 默认 + 任务默认
config = compose_config(task='hover')

# 完整组合
config = compose_config('path_following/default')

# 带运行时覆盖
config = compose_config(
    'path_following/default',
    reward_weights={'tracking': 2.0}
)
```

## EnvConfig 结构

`EnvConfig` 是统一的环境配置类，包含以下子配置：

```python
@dataclass
class EnvConfig:
    # 任务标识
    task: str = 'path_following'
    thrust_mode: str = 'manual'  # 'manual' 或 'auto'

    # 子配置
    vehicle: VehicleConfig          # 载具类型和推力控制器
    simulation: SimulationConfig    # 仿真参数
    navigation: NavigationConfig    # 导航参数
    observation: ObservationConfig  # 观测空间
    sensors: SensorConfig           # 传感器配置
    energy: EnergyConfig            # 能量监控

    # 世界配置
    world: WorldConfig              # 路径、海流、障碍物、地形
    bounds: Dict                    # 边界配置

    # 奖励配置
    rewards: List[str]              # 启用的奖励组件
    reward_weights: Dict[str, float]  # 奖励权重
    reward_configs: Dict            # 奖励组件详细配置

    # 任务特定配置
    task_config: Dict               # 任务参数
```

### 子配置详解

#### SimulationConfig

```python
@dataclass
class SimulationConfig:
    step_size: float = 0.1      # 仿真时间步长（秒）
    max_steps: int = 4000       # 最大步数
    min_reward: float = -1000.0 # 最小累积奖励（触发终止）
```

#### NavigationConfig

```python
@dataclass
class NavigationConfig:
    lookahead_distance: float = 3.0  # 前视距离（米）
    cruise_speed: float = 1.5        # 巡航速度（米/秒）
    waypoint_acceptance: float = 1.0 # 航点接受半径（米）
```

#### VehicleConfig

```python
@dataclass
class VehicleConfig:
    type: str = 'ntnu'       # 载具类型: 'ntnu', 'remus100', 'tt_auv'
    thrust_Kp: float = 2.0   # PI 推力控制器比例增益
    thrust_Ki: float = 1.5   # PI 推力控制器积分增益
```

#### ObservationConfig

```python
@dataclass
class ObservationConfig:
    observe_current: bool = True # 是否观测海流
```

#### SonarConfig

```python
@dataclass
class SonarConfig:
    horizontal_beams: int = 15      # 水平波束数
    vertical_beams: int = 15        # 垂直波束数
    horizontal_span: float = 140.0  # 水平扫描角度
    vertical_span: float = 140.0    # 垂直扫描角度
    range: float = 25.0             # 探测距离（米）
    frequency: float = 1.0          # 更新频率（Hz）
    mode: str = 'raw'               # 'raw' 或 'features'
```

#### EnergyConfig

```python
@dataclass
class EnergyConfig:
    enabled: bool = True                      # 是否启用能量监控
    penalty_coefficient: float = 0.1          # 能耗惩罚系数
    efficiency_coefficient: float = 0.05      # 效率奖励系数
```

## YAML 配置格式

### defaults.yaml 示例

```yaml
# 载具配置（包含推力控制器参数）
vehicle:
  type: ntnu        # 'ntnu', 'remus100', 'tt_auv'
  thrust_Kp: 2.0    # PI 推力控制器比例增益
  thrust_Ki: 1.5    # PI 推力控制器积分增益

# 任务
task: path_following
thrust_mode: auto

# 仿真参数
simulation:
  step_size: 0.1
  max_steps: 4000
  min_reward: -1000

# 导航参数
navigation:
  lookahead_distance: 3.0
  cruise_speed: 1.5
  waypoint_acceptance: 1.0

# 观测配置
observation:
  observe_current: true

# 传感器
sensors:
  sonar:
    horizontal_beams: 15
    vertical_beams: 15
    range: 25.0

# 能量
energy:
  enabled: true
  penalty_coefficient: 0.1

# 奖励
reward_weights:
  tracking: 0.6
  obstacle_avoidance: 0.4
  energy: 1.0

# 边界
bounds:
  margin:
    x: 100.0
    y: 100.0
  z:
    surface: 0.0
    seafloor: -50.0

# 世界
world:
  ocean: calm
  obstacles: moderate
  terrain: flat
```

### 任务配置示例

```yaml
# path_following/default.yaml
task: path_following

bounds:
  margin:
    x: 50.0
    y: 50.0

task_config:
  max_cross_track_error: 15.0
  goal_threshold: 5.0

reward_weights:
  progress: 1.0
  cross_track: 0.1
  heading: 0.05
  collision: 10.0
  goal: 10.0

world:
  path:
    type: curved
    n_waypoints: 5
  obstacles: sparse
  ocean: calm
```

## API 参考

### 核心函数

| 函数                                                | 描述                              |
| --------------------------------------------------- | --------------------------------- |
| `gym_ocean.make(config_or_name, render_mode, **overrides)` | **推荐** 统一工厂函数，自动选择环境类 |
| `Config.from_yaml(name, **overrides)`              | 从 YAML 预设加载配置              |
| `compose_config(name, task, **overrides)`          | 组合配置并返回字典（内部使用）    |
| `list_configs()`                                   | 列出所有可用预设                  |
| `list_tasks()`                                     | 列出所有可用任务                  |

### Config 方法

| 方法                                       | 描述                         |
| ------------------------------------------ | ---------------------------- |
| `Config.from_dict(data)`                  | 从字典创建                   |
| `Config.from_yaml(name, **overrides)`     | 从 YAML 预设创建             |
| `config.to_dict()`                        | 转换为嵌套字典               |
| `config.merge(overrides)`                 | 创建合并后的新配置           |

## 常见用法

### 查看可用配置

```python
from gym_ocean.config import list_configs, list_tasks

# 列出所有可用任务
print(list_tasks())
# ['path_following', 'hover', 'trajectory_tracking', ...]

# 列出所有可用预设
print(list_configs())
# ['path_following/default', 'hover/default', ...]
```

### 调试配置

```python
from gym_ocean.config import load_env_config

config = load_env_config('path_following/default')

# 查看配置内容
print(f"Task: {config.task}")
print(f"Max steps: {config.simulation.max_steps}")
print(f"Cruise speed: {config.navigation.cruise_speed}")
print(f"Sonar range: {config.sensors.sonar.range}")

# 导出为字典查看完整配置
import json
print(json.dumps(config.to_dict(), indent=2, default=str))
```

### 自定义奖励权重

```python
config = load_env_config(
    'path_following/default',
    reward_weights={
        'tracking': 1.0,
        'obstacle_avoidance': 0.8,
        'energy': 0.5
    }
)
```

### 修改世界配置

```python
config = load_env_config(
    'path_following/default',
    world={
        'ocean': 'rough',
        'obstacles': 'dense',
        'path': {'type': 'helix', 'n_waypoints': 10}
    }
)
```

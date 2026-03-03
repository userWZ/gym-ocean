# gym-ocean 配置系统

## 目录结构

```
config/
├── __init__.py              # 配置加载 API
├── config.py                # Config, SonarConfig
├── task_config.py           # BaseTaskConfig + 7 个任务子类
├── environs_config.py       # EnvironsConfig, OceanConfig, TerrainConfig, BoundsConfig
├── defaults.yaml            # 全局默认参数
├── path_following/          # 路径跟踪任务
├── hover/                   # 悬停任务
├── trajectory_tracking/     # 轨迹跟踪任务
├── docking/                 # 对接任务
├── data_collection/         # 数据采集任务
├── terrain_following/       # 地形跟踪任务
├── tidal_nav/               # 潮流导航任务
└── residual_rl/             # Residual RL 预设
```

## 快速开始

```python
import gym_ocean

# 从 YAML 配置创建环境
env = gym_ocean.make('path_following/curriculum/beginner')

# 手动加载配置
from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv

config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config)
```

## 配置组合规则

按以下顺序合并（后者覆盖前者）：

1. `defaults.yaml` — 全局默认
2. `{task}/default.yaml` — 任务默认
3. 预设配置文件
4. 运行时覆盖参数

## Config 结构

```
Config (顶层)
├── task, thrust_mode, vehicle_type
├── step_size, max_steps, min_reward
├── observe_current, energy_enabled
├── auto_thrust: {Kp, Ki}
├── sonar: SonarConfig
├── env: EnvironsConfig
│   ├── ocean: OceanConfig
│   ├── terrain: TerrainConfig
│   └── bounds: BoundsConfig
├── rewards, reward_weights, reward_configs
└── task_config: BaseTaskConfig (按 task 类型分发到子类)
```

## TaskConfig 层级

每个任务有独立的 TaskConfig 子类，字段全部为显式类型：

| 任务 | 配置类 | 专有字段 |
|------|--------|---------|
| path_following | `PathFollowingTaskConfig` | `lookahead_distance`, `max_cross_track_error`, `goal_threshold`, `vortex_min_distance_ratio` |
| hover | `HoverTaskConfig` | `spawn_center`, `spawn_radius`, `position_tolerance`, `hold_duration`, `max_position_error` |
| docking | `DockingTaskConfig` | `docking_distance`, `alignment_threshold`, `max_distance`, `docking_station`, `randomization` |
| trajectory_tracking | `TrajectoryTrackingTaskConfig` | `trajectory_duration`, `max_position_error`, `trajectory_K_p`, `trajectory_K_d` |
| data_collection | `DataCollectionTaskConfig` | `n_nodes`, `max_collections`, `safe_dist`, `collection_radius`, ... |
| terrain_following | `TerrainFollowingTaskConfig` | `clearance_range`, `y_amplitude`, `randomness`, `lookahead_distance`, ... |
| tidal_nav | `TidalNavTaskConfig` | `goal_threshold`, `max_goal_distance`, `spawn_distance_range` |

所有子类共享 `BaseTaskConfig` 的字段：
- `path: PathConfig` — 路径生成参数
- `obstacles: ObstacleConfig` — 障碍物配置
- `cruise_speed` — 自动推力控制器巡航速度
- `max_roll` / `max_pitch` — 姿态截断阈值

`Config.from_dict` 根据 `task` 字段自动分发到正确的子类。

## YAML 配置示例

```yaml
task: terrain_following

env:
  ocean: moderate
  terrain:
    preset: slope
  bounds:
    x: [-250, 250]
    y: [-250, 250]

task_config:
  path:
    type: terrain_following
    n_waypoints: 10
  obstacles:
    preset: sparse
  clearance_range: [5.0, 12.0]
  y_amplitude: 30.0
  lookahead_distance: 3.0

rewards:
  - tracking
  - clearance
reward_weights:
  tracking: 0.6
  clearance: 0.4
```

## API 参考

| 函数 | 描述 |
|------|------|
| `Config.from_yaml(name, **overrides)` | 从 YAML 预设加载配置 |
| `Config.from_dict(data)` | 从字典创建 |
| `compose_config(name, task, **overrides)` | 组合配置（内部使用） |
| `list_configs()` | 列出所有可用预设 |
| `list_tasks()` | 列出可用任务 |
| `resolve_task_config(task, data)` | 按任务名分发到对应 TaskConfig 子类 |

# gym-ocean 配置系统

## 目录结构

```
config/
├── _core/                      # 配置核心实现
│   ├── config.py               # Config, FLSConfig
│   ├── task_config.py          # BaseTaskConfig + 7 个任务子类
│   ├── environs_config.py      # EnvironsConfig, CurrentConfig, TerrainConfig, BoundsConfig
│   └── loader.py               # YAML 加载与组合
├── __init__.py                 # 配置模块公共 API
├── defaults.yaml               # 全局默认参数
├── path_following/             # 路径跟踪任务（含 matrix/trainability/robustness）
├── hover/                      # 悬停任务
├── trajectory_tracking/        # 轨迹跟踪任务
├── docking/                    # 对接任务
├── data_collection/            # 数据采集任务
├── terrain_following/          # 地形跟踪任务
├── tidal_nav/                  # 潮流导航任务
└── residual_rl/                # Residual RL 预设
```

## 难度层级预设

训练可用性实验使用任务内的 `trainability/` 子目录，鲁棒性和单环境元素扫描使用
`robustness/` 子目录，长期主基准使用 `benchmarks/` 子目录。不要在仓库外、
`algorithms/` 或 `documents/` 中另建可复用环境实验配置；这些位置只保存引用、
记录或 run 级快照。
例如：

```text
waypoint_nav/trainability/easy
target_tracking/trainability/medium
trajectory_tracking/trainability/hard
```

层级约定：

| 层级 | 用途 | 典型调节项 |
|------|------|------------|
| `easy` | 首个可训练控制器、入口 sanity、短 PPO smoke | calm current、flat terrain、短距离、无障碍、宽成功阈值 |
| `medium` | 日常主力训练、确认任务机制稳定 | moderate current、slope terrain、更长距离、更严格阈值 |
| `hard` | 鲁棒性训练、后期 stress/pilot | rough current、complex terrain、稀疏障碍、更长 horizon、更严格阈值 |

难度 preset 只控制环境：`env`、`task_config`、`rewards`、`reward_weights`、
`reward_configs`、`max_steps`、`step_size` 和传感器/观测开关。训练步数、seed、GPU、
PPO/SAC 参数不写入 `gym_ocean/config/`，由 `algorithms/<method>/` 的训练配置和
run 记录负责。

论文实验矩阵可在任务目录根部维护 `matrix.yaml` 和 `matrix.md`。`matrix.yaml`
记录难度轴、打分规则和固定语义；`matrix.md` 记录便于查看的一行一个 scenario
的表格，用于论文笔记、筛选和 sweep 规划。二者都是索引文件，不作为
`gym_ocean.make()` 或 `compose_config()` 的 scenario 名直接加载；训练入口使用
Markdown 表格中的 `Scenario` 列。

## 快速开始

```python
import gym_ocean

# 从 YAML 配置创建环境
env = gym_ocean.make('terrain_following/default')
env = gym_ocean.make('waypoint_nav/trainability/easy')

# 手动加载配置
from gym_ocean.config import Config
from gym_ocean.envs import TerrainFollowingEnv

config = Config.from_yaml('terrain_following/default')
env = TerrainFollowingEnv(env_config=config)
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
├── observe_current, observe_energy, energy_enabled
├── auto_thrust: {Kp, Ki}
├── fls: FLSConfig
├── env: EnvironsConfig
│   ├── current: CurrentConfig
│   ├── terrain: TerrainConfig
│   └── bounds: BoundsConfig
├── rewards, reward_weights, reward_configs
└── task_config: BaseTaskConfig (按 task 类型分发到子类)
```

## TaskConfig 层级

每个任务有独立的 TaskConfig 子类，字段全部为显式类型：

| 任务 | 配置类 | 专有字段 |
|------|--------|---------|
| path_following | `PathFollowingTaskConfig` | `path`, `lookahead_distance`, `waypoint_acceptance`, `max_cross_track_error`, `goal_threshold`, `vortex_min_distance_ratio` |
| hover | `HoverTaskConfig` | `spawn_center`, `spawn_radius`, `position_tolerance`, `hold_duration`, `max_position_error` |
| docking | `DockingTaskConfig` | `docking_distance`, `alignment_threshold`, `max_distance`, `docking_station`, `approach_cone`, `beacons`, `randomization` |
| trajectory_tracking | `TrajectoryTrackingTaskConfig` | `path`, `trajectory_duration`, `max_position_error`, `trajectory_K_p`, `trajectory_K_d` |
| data_collection | `DataCollectionTaskConfig` | `n_nodes`, `max_collections`, `safe_dist`, `collection_radius`, `buffer_capacity`, ... |
| terrain_following | `TerrainFollowingTaskConfig` | `path`, `clearance_range`, `y_amplitude`, `randomness`, `lookahead_distance`, `waypoint_acceptance`, `max_cross_track_error`, `goal_threshold` |
| tidal_nav | `TidalNavTaskConfig` | `goal_threshold`, `max_goal_distance`, `spawn_distance_range` |

所有子类共享 `BaseTaskConfig` 的字段：
- `obstacles: ObstacleConfig` — 障碍物配置
- `seed` — 随机种子
- `cruise_speed` — 自动推力控制器巡航速度（默认 1.5）
- `max_roll` / `max_pitch` — 姿态截断阈值

仅 `PathFollowingTaskConfig`、`TerrainFollowingTaskConfig`、`TrajectoryTrackingTaskConfig` 拥有 `path: PathConfig` 字段。

`Config.from_dict` 根据 `task` 字段自动分发到正确的子类。

## PathConfig 字段

`PathConfig` 仅包含路径生成相关字段：

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `type` | `random_3d` | 路径类型: `random`, `random_3d`, `straight`, `curved`, `waypoints` |
| `n_waypoints` | 10 | 航点数量 |
| `waypoints` | None | 自定义航点列表 |
| `complexity` | `medium` | 复杂度: `simple`, `medium`, `complex` |
| `depth_range` | (-5, -30) | 深度范围 |
| `spread` | 200.0 | 路径展开距离 |

## ObstacleConfig 字段

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `preset` | `none` | 预设: `none`, `sparse`, `moderate`, `dense` |
| `count` | None | 障碍物数量 |
| `placement` | `random` | 放置方式: `random`, `on_path` |
| `radius_min` / `radius_max` | 3.0 / 8.0 | 半径范围 |
| `moving` | True | 是否移动 |
| `moving_ratio` | 1.0 | 移动比例 |
| `max_speed` / `min_speed` | 1.0 / 0.3 | 速度范围 |
| `current_coupling` | 0.8 | 洋流耦合度 |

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
    spread: 200.0
  obstacles:
    preset: sparse
  clearance_range: [5.0, 12.0]
  y_amplitude: 30.0
  randomness: 0.3
  lookahead_distance: 3.0

rewards:
  - tracking
  - clearance
reward_weights:
  tracking: 0.6
  clearance: 0.4
```

## 注意事项

- `env.ocean` 在 Config 加载时映射为 `env.current`（`CurrentConfig`）
- 任务特定字段（如 `clearance_range`）必须直接放在 `task_config:` 下，不能嵌套在 `path:` 中
- `path:` 下仅接受 `PathConfig` 的字段（`type`, `n_waypoints`, `waypoints`, `complexity`, `depth_range`, `spread`）
- 不在 TaskConfig 子类中声明的字段会被 `from_dict` 静默忽略
- `constraints:` 段用于 Safe RL 训练脚本，不属于 Config 系统

## API 参考

| 函数 | 描述 |
|------|------|
| `Config.from_yaml(name, **overrides)` | 从 YAML 预设加载配置 |
| `Config.from_dict(data)` | 从字典创建 |
| `compose_config(name, task, **overrides)` | 组合配置（内部使用） |
| `list_configs()` | 列出所有可用预设 |
| `list_tasks()` | 列出可用任务 |
| `resolve_task_config(task, data)` | 按任务名分发到对应 TaskConfig 子类 |

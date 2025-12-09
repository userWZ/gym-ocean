# gym-ocean 配置系统指南

## 配置目录结构

```
gym_ocean/config/
├── defaults.yaml                    # 全局默认配置
├── path_following/
│   ├── default.yaml                 # 路径跟踪默认配置
│   ├── curriculum/                  # 课程学习配置
│   ├── benchmarks/                  # 基准测试配置
│   ├── safe_rl/                     # 安全强化学习配置
│   └── tests/                       # 测试配置
├── hover/
│   ├── default.yaml
│   ├── benchmarks/
│   └── safe_rl/
├── trajectory_tracking/
│   └── default.yaml
├── docking/
│   ├── default.yaml
│   └── benchmarks/
├── area_coverage/
│   └── default.yaml
└── data_collection/
    └── default.yaml
```

## 配置层级

配置按以下优先级合并（后者覆盖前者）：

1. `defaults.yaml` - 全局默认值
2. `{task}/default.yaml` - 任务默认值
3. 用户传入的 `config` 字典

## 统一配置格式

### 环境直接使用的格式（扁平化）

```yaml
# ============ 仿真参数 ============
step_size: 0.1              # 仿真步长（秒）
max_t_steps: 2000           # 最大步数
min_reward: -50.0           # 最小奖励阈值

# ============ 导航参数 ============
la_dist: 10.0               # 前瞻距离
cruise_speed: 1.5           # 巡航速度
accept_rad: 5.0             # 航点接受半径

# ============ 传感器参数 ============
sensor_suite: [15, 15]      # 声纳波束数 [水平, 垂直]
sensor_span: [140, 140]     # 声纳张角（度）
sonar_range: 25.0           # 声纳范围（米）

# ============ 任务参数（按任务类型） ============
# PathFollowing
max_cross_track_error: 15.0
goal_threshold: 5.0

# Hover
position_tolerance: 1.0
hold_duration: 100
max_position_error: 20.0

# TrajectoryTracking
max_position_error: 10.0

# Docking
docking_distance: 1.0
alignment_threshold: 10     # 度
max_distance: 50.0

# AreaCoverage
bounds: [0, 100, 0, 100]    # [x_min, x_max, y_min, y_max]
resolution: 5.0
sensor_radius: 10.0
target_coverage: 0.95

# DataCollection
border_x: 200.0
border_y: 200.0
border_z: 100.0
n_nodes: 10
collection_radius: 15.0
max_collections: 5

# ============ 奖励权重 ============
reward_weights:
  # PathFollowing 奖励组件
  progress: 1.0             # 前进奖励
  cross_track: 0.1          # 横向误差惩罚
  heading: 0.05             # 航向误差惩罚
  collision: 10.0           # 碰撞惩罚
  goal: 10.0                # 到达目标奖励
  
  # Hover 奖励组件
  position: 0.1             # 位置误差惩罚
  velocity: 0.05            # 速度惩罚
  stable: 0.1               # 稳定奖励
  success: 10.0             # 成功奖励
  
  # Docking 奖励组件
  distance: 0.5             # 距离变化奖励
  alignment: 0.05           # 对准惩罚
  docked: 10.0              # 对接成功奖励
  
  # AreaCoverage 奖励组件
  coverage: 1.0             # 覆盖进度奖励
  new_cell: 0.1             # 新单元格奖励
  revisit: 0.01             # 重访惩罚
  milestone: 2.0            # 里程碑奖励
  complete: 10.0            # 完成奖励
```

## 使用方式

### 方式1：直接传入配置字典

```python
from gym_ocean.envs import PathFollowingEnv, HoverEnv

# 使用默认配置
env = PathFollowingEnv()

# 自定义配置（与默认配置深度合并）
env = PathFollowingEnv(config={
    'max_cross_track_error': 10.0,
    'reward_weights': {
        'progress': 2.0,
        'collision': 20.0,
    }
})

# Hover 环境
env = HoverEnv(config={
    'position_tolerance': 2.0,
    'hold_duration': 50,
    'reward_weights': {
        'position': 0.2,
        'success': 20.0,
    }
})
```

### 方式2：从 YAML 文件加载

```python
from gym_ocean.config import compose_config, create_env_from_config

# 加载并组合配置
config = compose_config('path_following/curriculum/beginner')

# 直接创建环境
env = create_env_from_config('path_following/benchmarks/path_accuracy')

# 带覆盖的创建
env = create_env_from_config(
    'hover/default',
    reward_weights={'position': 0.5}
)
```

### 方式3：使用 AUVEnv 工厂

```python
from gym_ocean.envs import AUVEnv

# 按任务类型创建
env = AUVEnv(task='path_following')
env = AUVEnv(task='hover', config={'position_tolerance': 2.0})
```

## 各环境的奖励组件

| 环境 | 奖励组件 | 默认值 | 类型 |
|-----|---------|--------|------|
| **PathFollowingEnv** | | | |
| | progress | 1.0 | 奖励 |
| | cross_track | 0.1 | 惩罚 |
| | heading | 0.05 | 惩罚 |
| | collision | 10.0 | 惩罚 |
| | goal | 10.0 | 奖励 |
| **HoverEnv** | | | |
| | position | 0.1 | 惩罚 |
| | velocity | 0.05 | 惩罚 |
| | stable | 0.1 | 奖励 |
| | collision | 10.0 | 惩罚 |
| | success | 10.0 | 奖励 |
| **TrajectoryTrackingEnv** | | | |
| | position | 0.1 | 惩罚 |
| | velocity | 0.05 | 惩罚 |
| | collision | 10.0 | 惩罚 |
| | complete | 10.0 | 奖励 |
| **DockingEnv** | | | |
| | distance | 0.5 | 奖励 |
| | alignment | 0.05 | 惩罚 |
| | collision | 10.0 | 惩罚 |
| | docked | 10.0 | 奖励 |
| **AreaCoverageEnv** | | | |
| | coverage | 1.0 | 奖励 |
| | new_cell | 0.1 | 奖励 |
| | revisit | 0.01 | 惩罚 |
| | milestone | 2.0 | 奖励 |
| | collision | 10.0 | 惩罚 |
| | complete | 10.0 | 奖励 |
| **DataCollectionEnv** | | | |
| | distance | 40.0 | 惩罚 |
| | collection | 40.0 | 奖励 |
| | collision | 10.0 | 惩罚 |
| | boundary | 6.0 | 惩罚 |
| | terrain | 12.0 | 惩罚 |
| | energy | 0.1 | 惩罚 |
| | overflow | 5.0 | 惩罚 |

**注意**：配置中使用正值，环境内部会自动将惩罚项转为负值。

## 任务参数

| 环境 | 参数 | 默认值 | 说明 |
|-----|------|--------|------|
| **PathFollowingEnv** | | | |
| | max_cross_track_error | 15.0 | 最大横向误差（超过则截断） |
| | goal_threshold | 5.0 | 目标到达阈值 |
| **HoverEnv** | | | |
| | position_tolerance | 1.0 | 位置容差（稳定判定） |
| | hold_duration | 100 | 需要保持的步数 |
| | max_position_error | 20.0 | 最大位置误差（超过则截断） |
| **TrajectoryTrackingEnv** | | | |
| | max_position_error | 10.0 | 最大位置误差 |
| **DockingEnv** | | | |
| | docking_distance | 1.0 | 对接距离阈值 |
| | alignment_threshold | 10 | 对准角度阈值（度） |
| | max_distance | 50.0 | 最大距离（超过则截断） |
| **AreaCoverageEnv** | | | |
| | bounds | [0,100,0,100] | 覆盖区域边界 |
| | resolution | 5.0 | 网格分辨率 |
| | sensor_radius | 10.0 | 传感器覆盖半径 |
| | target_coverage | 0.95 | 目标覆盖率 |
| **DataCollectionEnv** | | | |
| | border_x/y/z | 200/200/100 | 环境边界 |
| | n_nodes | 10 | 传感器节点数 |
| | collection_radius | 15.0 | 数据收集半径 |
| | max_collections | 5 | 目标收集次数 |

## 示例配置文件

### path_following/default.yaml

```yaml
task: path_following

# 任务参数
task_config:
  max_cross_track_error: 15.0
  goal_threshold: 5.0

# 奖励权重
reward_weights:
  progress: 1.0
  cross_track: 0.1
  heading: 0.05
  collision: 10.0
  goal: 10.0

# 世界配置
world:
  path:
    type: curved
    n_waypoints: 5
  obstacles: sparse
  ocean: calm
```

### hover/default.yaml

```yaml
task: hover

# 任务参数
position_tolerance: 1.0
hold_duration: 100
max_position_error: 20.0

# 奖励权重
reward_weights:
  position: 0.1
  velocity: 0.05
  stable: 0.1
  collision: 10.0
  success: 10.0

# 世界配置
world:
  obstacles: none
  ocean: calm
```

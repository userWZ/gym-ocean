# 任务初始化逻辑与参数对应关系

本文档详细描述各任务环境的初始化流程、参数来源及其相互依赖关系。

---

## 目录

1. [整体初始化流程](#整体初始化流程)
2. [BaseAUVEnv 基类初始化](#baseauvenv-基类初始化)
3. [各任务初始化详解](#各任务初始化详解)
   - [PathFollowingEnv](#1-pathfollowingenv)
   - [HoverEnv](#2-hoverenv)
   - [TrajectoryTrackingEnv](#3-trajectorytrackingenv)
   - [DockingEnv](#4-dockingenv)
   - [DataCollectionEnv](#5-datacollectionenv)
4. [参数依赖关系图](#参数依赖关系图)
5. [配置参数速查表](#配置参数速查表)

---

## 整体初始化流程

```
构造函数 __init__()
    │
    ├── 合并配置 (defaults.yaml + user config)
    ├── 创建 BoundsConfig
    ├── 创建 WorldConfig
    ├── 初始化 Vehicle
    ├── 初始化 Physics (步数限制、碰撞检测)
    ├── 初始化 Navigation (PathFollower, TrajectoryTracker)
    ├── 初始化 ObservationSystem
    ├── 初始化 ThrustController (if auto mode)
    └── 设置 action/observation space
          │
reset()   │
    │     │
    ├── 生成 World (WorldGenerator.generate)
    │       ├── 生成 Path + Waypoints
    │       ├── 计算 Bounds (从 waypoints)
    │       ├── 生成 Terrain (使用 bounds)
    │       ├── 生成 Obstacles (使用 bounds)
    │       ├── 生成 Current
    │       └── 生成 InitialState
    │
    ├── 重置 Vehicle (initial_state)
    ├── 重置 Navigation
    ├── _task_reset() [子类实现]
    ├── 初始化 Renderer (延迟，使用 bounds)
    └── 返回 observation
```

---

## 初始化流程图（文本版）

```
配置合并 (defaults.yaml + user config)
        │
        ▼
BoundsConfig 计算 (margin + z 范围)
        │
        ▼
WorldGenerator.generate()
    │   ├─ 生成 Path/QPMI (依配置/航点)
    │   ├─ 由航点计算 Bounds.xy
    │   ├─ 生成 Terrain (使用 bounds)
    │   ├─ 生成 Obstacles (避免重叠、终点)
    │   ├─ 生成 Current (ocean preset)
    │   └─ 生成 InitialState (对齐第二航点方向)
    │           └─ 校验：水柱范围 + 障碍/海底净空
        │
        ▼
BaseAUVEnv.reset()
    ├─ 重置 Vehicle / Navigation / Sensors
    ├─ _task_reset()（各任务逻辑校验/状态）
    ├─ 初始化 Renderer（延迟，需 bounds）
    └─ 返回 observation, info
```

---

## BaseAUVEnv 基类初始化

### 构造参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `world` | `WorldConfig` | `None` | 显式世界配置 |
| `world_preset` | `str` | `None` | 世界预设名称 |
| `thrust_mode` | `str` | `'manual'` | 推力模式: `'manual'` (3D) / `'auto'` (2D) |
| `config` | `Dict` | `None` | 配置覆盖 |
| `render_mode` | `str` | `None` | 渲染模式: `'human'` / `'rgb_array'` |
| `bounds_config` | `Dict` | `None` | 边界配置 |

### 关键配置项 (defaults.yaml)

```yaml
# 仿真参数
simulation:
  step_size: 0.1          # 仿真步长 (秒)
  max_steps: 4000         # 最��步数
  min_reward: -1000       # 最小奖励阈值

# 导航参数
navigation:
  lookahead_distance: 3.0  # 前视距离
  cruise_speed: 1.5        # 巡航速度
  waypoint_acceptance: 1.0 # 航点接受半径

# 载具
vehicle:
  type: ntnu              # 载具类型

# 边界配置
bounds:
  margin:
    x: 100.0
    y: 100.0
  z:
    surface: 0.0
    seafloor: -50.0
    surface_margin: 2.0
    seafloor_margin: 3.0
```

---

## 各任务初始化详解

### 1. PathFollowingEnv

**任务目标**: 跟踪预定义路径并到达目标点

**初始化流程**:
```
__init__()
    ├── super().__init__() [BaseAUVEnv]
    ├── ���取任务参数:
    │     ├── max_cross_track_error (默认 15.0)
    │     └── goal_threshold (默认 5.0)
    └── 加载奖励权重

_task_reset()
    ├── path_follower.reset()
    ├── 创建 WaypointManager (使用 path.waypoints)
    └── 返回任务信息
```

**参数对应关系**:

| 参数 | 配置路径 | 默认值 | 依赖 |
|------|----------|--------|------|
| `max_cross_track_error` | `config['max_cross_track_error']` | 15.0 | - |
| `goal_threshold` | `config['goal_threshold']` | 5.0 | - |
| `accept_rad` | `config['accept_rad']` | 5.0 | WaypointManager |
| `path.waypoints` | `WorldConfig.path.waypoints` | 随机生成 | QPMI path |
| `path.n_waypoints` | `WorldConfig.path.n_waypoints` | 5 | 路径生成 |
| `path.depth_range` | `WorldConfig.path.depth_range` | (-5, -30) | 路径生成 |

**奖励权重**:
```yaml
reward_weights:
  progress: 1.0      # 前进奖励
  cross_track: 0.1   # 横向误差惩罚
  heading: 0.05      # 航向误差惩罚
  collision: 10.0    # 碰撞惩罚
  goal: 10.0         # 到达目标奖励
```

**Bounds 计算**: `bounds.compute_from_points(waypoints)`

**初始化约束校验（代码已实现）**:
- 配置约束：`max_cross_track_error`、`goal_threshold`、`accept_rad` 必须为正且为有限数；所有奖励权重需为有限数值，违规直接 `ValueError`。
- 路径/航点约束：`path` 不得为 `None`，`path.waypoints` 必须存在且长度≥2、全为有限数，航点 z 必须位于 `bounds.operational_z_range` 内，禁止零长度路径段，否则抛出异常。
- 初始状态约束（WorldGenerator）：生成初始位姿后检查深度位于安全水柱内，且与障碍物、海底的净空大于安全半径（来自车辆配置的 safety_radius，默认 1.0），否则抛出异常。

**初始化要素速览**:
- 配置合并：`config/defaults.yaml` + 用户 `config` 深度合并，任务默认 `path_following`。关键键：`step_size`、`max_t_steps`、`min_reward`、`la_dist`、`cruise_speed`、`accept_rad`、`max_cross_track_error`、`goal_threshold`、`reward_weights`、`bounds.*`、`world.*`、`vehicle.type`。
- Bounds：`BoundsConfig.from_config` 读取 margin/z；生成航点后 `compute_from_points` 得 x/y；`operational_z_range` = `[seafloor+margin, surface-margin]`。
- 世界生成（WorldGenerator）：路径按 `world.path.type`（hover/waypoints/straight/curved/helix/random_3d 等）构造 QPMI；障碍按 preset/count/placement 采样（random/on_path/around_goal），半径区间 [radius_min, radius_max]，避免相互/终点重叠，可移动；海流按 ocean preset；地形按 terrain preset 或数据源；初始状态默认首航点，若有第二航点则对齐航向/俯仰，初速 0.5 m/s（hover 用 hover_position）；初始位姿通过水柱与净空校验。
- 车辆初始化：`vehicle.type` (ntnu/remus100/tt_auv)，`step_size` 传入车辆配置；安全半径来自车辆配置，供碰撞与初始校验。
- 导航组件：`PathFollower`（lookahead=`la_dist`，`cruise_speed`）、`TrajectoryTracker`；`WaypointManager` 在 `_task_reset` 创建。
- 观测/动作空间：`thrust_mode` 决定动作维度（auto 2D、manual 3D）；观测空间由 `ObservationManager` + 任务观测（PathFollowing 额外观测为 0）。
- Step 流程：动作补全/裁剪 → 海流/障碍更新 → 动力学积分 → 传感器/碰撞 → 任务 step（进度+航向误差）→ 奖励（进度、横向/航向误差、碰撞、到达）→ 终止/截断（到达/碰撞/横向超限/步数或奖励下界）。
- 碰撞与约束：`CollisionDetector` 使用安全半径+障碍半径；地形用 clearance 判撞底；`ConstraintEvaluator` 评估碰撞、能量（可选）、速度、姿态成本。
- 随机种子：`reset(seed)` 会设 numpy、动作/观测空间和 `world_config.seed`，确保生成路径/障碍/初始状态一致。

---

### 2. HoverEnv

**任务目标**: 在目标点保持位置

**初始化流程**:
```
__init__()
    ├── super().__init__() [BaseAUVEnv]
    ├── 读取任务参数:
    │     ├── position_tolerance (默认 1.0)
    │     ├── hold_duration (默认 100)
    │     └── max_position_error (默认 20.0)
    └── 加载奖励权重

_task_reset()
    ├── 获取 hover_position:
    │     └── 优先: world_config.path.hover_position
    │     └── 备选: path(0.0)
    ├── 重置 consecutive_stable_steps
    └── 返回任务信息
```

**参数对应关系**:

| 参数 | 配置路径 | 默认值 | 依赖 |
|------|----------|--------|------|
| `position_tolerance` | `config['position_tolerance']` | 1.0 | 稳定判定 |
| `hold_duration` | `config['hold_duration']` | 100 | 成功判定 (步数) |
| `max_position_error` | `config['max_position_error']` | 20.0 | 截断判定 |
| `hover_position` | `WorldConfig.path.hover_position` | [0, 0, -10] | 目标位置 |

**奖励权重**:
```yaml
reward_weights:
  position: 0.1      # 位置误差惩罚
  velocity: 0.05     # 速度惩罚
  stable: 0.1        # 稳定奖励
  collision: 10.0    # 碰撞惩罚
  success: 10.0      # 成功奖励
```

**Bounds 计算**: `bounds.compute_from_center(hover_position)` (推荐，但当前实现使用 compute_from_points)

**路径生成特殊处理**:
```python
# hover 类型生成最小有效路径
waypoints = [
    hover_pos,
    hover_pos + [10, 0, 0],
    hover_pos + [20, 10, 0],
]
```

---

### 3. TrajectoryTrackingEnv

**任务目标**: 跟踪时间参数化轨迹

**初始化流程**:
```
__init__(trajectory=None)
    ├── 保存外部 trajectory
    ├── super().__init__() [BaseAUVEnv]
    ├── 读取任务参数:
    │     └── max_position_error (默认 10.0)
    └── 加载奖励权重

_task_reset()
    ├── trajectory_tracker.reset()
    ├── 获取 trajectory_duration:
    │     └── 优先: trajectory.duration
    │     └── 备选: world_config.path.trajectory_duration
    └── 返回任务信息
```

**参数对应关系**:

| 参数 | 配置路径 | 默认值 | 依赖 |
|------|----------|--------|------|
| `max_position_error` | `config['max_position_error']` | 10.0 | 截断判定 |
| `trajectory` | 构造参数 / `self.trajectory` | None | 外部传入 |
| `trajectory_duration` | `WorldConfig.path.trajectory_duration` | None | 时间参数 |
| `trajectory_velocity` | `WorldConfig.path.trajectory_velocity` | 1.5 | 轨迹速度 |
| `trajectory_K_p` | `config['trajectory_K_p']` | 1.0 | 跟踪器增益 |
| `trajectory_K_d` | `config['trajectory_K_d']` | 2.0 | 跟踪器增益 |

**奖励权重**:
```yaml
reward_weights:
  position: 0.1      # 位置误差惩罚
  velocity: 0.05     # 速度误差惩罚
  collision: 10.0    # 碰撞惩罚
  complete: 10.0     # 完成奖励
```

**Bounds 计算**: `bounds.compute_from_points(waypoints)`

---

### 4. DockingEnv

**任务目标**: 接近并与目标站对接

**初始化流程**:
```
__init__(docking_position=None)
    ├── 保存外部 docking_position
    ├── super().__init__() [BaseAUVEnv]
    ├── 读取任务参数:
    │     ├── docking_distance (默认 1.0)
    │     ├── alignment_threshold (默认 10°)
    │     └── max_distance (默认 50.0)
    ├── 加载对接站配置:
    │     └── _load_docking_station_config()
    └── 加载奖励权重

_task_reset()
    ├── _randomize_docking_station():
    │     ├── 位置确定 (优先级):
    │     │     1. external_docking_position
    │     │     2. randomization.enabled -> 随机生成
    │     │     3. path.waypoints[-1]
    │     │     4. [0, 0, 0]
    │     └── 方向确定 (如果 randomization.enabled)
    └── 返回任务信息
```

**参数对应关系**:

| 参数 | 配置路径 | 默��值 | 依赖 |
|------|----------|--------|------|
| `docking_distance` | `config['docking_distance']` | 1.0 | 对接成功距离 |
| `alignment_threshold` | `config['alignment_threshold']` | 10° | 对准角度阈值 |
| `max_distance` | `config['max_distance']` | 50.0 | 最大允许距离 |
| `docking_position` | 构造参数 / path.waypoints[-1] | None | 对接位置 |

**对接站配置**:
```yaml
docking_station:
  type: cylinder
  radius: 3.0
  height: 2.0
  dock_opening:
    radius: 1.5
    depth: 2.0
  approach_cone:
    length: 15.0
    angle: 30
    visible: true
  beacons:
    count: 4
    radius: 0.4
    color: yellow
  randomization:
    enabled: false
    position:
      x_range: [30, 100]
      y_range: [-50, 50]
      z_range: [-40, -15]
    direction:
      mode: fixed  # fixed / random_horizontal / random_3d
      fixed_direction: [1, 0, 0]
```

**奖励权重**:
```yaml
reward_weights:
  distance: 0.5      # 接近奖励
  alignment: 0.05    # 对准惩罚
  collision: 10.0    # 碰撞惩罚
  docked: 10.0       # 对接成功奖励
```

**Bounds 计算**: `bounds.compute_from_two_points(initial_pos, docking_pos)` (推荐)

---

### 5. DataCollectionEnv

**任务目标**: 前往传感器节点收集数据

**初始化流程**:
```
__init__()
    ├── super().__init__() [BaseAUVEnv]
    ├── 读取任务参数:
    │     ├── safe_dist (默认 10.0)
    │     ├── n_nodes (默认 10)
    │     ├── lambda_options (默认 [4, 6, 9, 12])
    │     ├── buffer_capacity (默认 5000.0)
    │     ├── collection_radius (默认 15.0)
    │     ├── max_collections (默认 5)
    │     └── 通信参数 (frequency_khz, bandwidth, transmit_power)
    └── 加载奖励权重

_task_reset()
    ├── 从 terrain 获取边界:
    │     ├── _x_min, _x_max = terrain.x_min, terrain.x_max
    │     ├── _y_min, _y_max = terrain.y_min, terrain.y_max
    │     └── _z_min, _z_max = terrain.terrain_data.min(), 0
    ├── _reset_vehicle_position() [随机安全位置]
    ├── _generate_sensor_nodes() [在地形上生成]
    ├── _select_target_node() [基于优先级选择]
    └── 返回任务信息
```

**参数对应关系**:

| 参数 | 配置路径 | 默认值 | 依赖 |
|------|----------|--------|------|
| `safe_dist` | `config['safe_dist']` | 10.0 | 安全距离 |
| `n_nodes` | `config['n_nodes']` | 10 | 传感器节点数 |
| `lambda_options` | `config['lambda_options']` | [4,6,9,12] | ��据到达率选项 |
| `buffer_capacity` | `config['buffer_capacity']` | 5000.0 | 缓冲区容量 |
| `collection_radius` | `config['collection_radius']` | 15.0 | 采集半径 |
| `max_collections` | `config['max_collections']` | 5 | 最大采集次数 |
| `target_selection_lambda` | `config['target_selection_lambda']` | 0.05 | 目标选择权重 |

**通信参数**:
```yaml
frequency_khz: 20.0      # 通信频率 (kHz)
bandwidth: 1.0           # 带宽
transmit_power: 9e-2     # 发射功率
```

**奖励权重**:
```yaml
reward_weights:
  distance: 40.0     # 距离惩罚 (归一化)
  collection: 40.0   # 采集奖励
  collision: 10.0    # 碰撞惩罚
  boundary: 6.0      # 边界惩罚
  terrain: 12.0      # 地形距离惩罚
  energy: 0.1        # 能耗惩罚
  overflow: 5.0      # 数据溢出惩罚
```

**Bounds 计算**: 直接使用 terrain 边界

**特殊观测**: 额外 12 维任务观测
```python
# 1. 到目标的相对位置 (归一化): 3
# 2. AUV 位置 (归一化): 3
# 3. 海流速度: 2
# 4. 地形距离 (归一化): 1
# 5. 航向角 (归一化): 1
# 6. 任务进度: 2 (collection_progress, overflow_ratio)
```

---

## 参数依赖关系图

```
WorldConfig
    │
    ├── PathConfig ─────────────────────────┐
    │     ├── type                          │
    │     ├── n_waypoints                   │
    │     ├── waypoints ───────────────────►│ waypoints
    │     ├── hover_position ──────────────►│ (用于 Hover)
    │     ├── trajectory_duration ─────────►│ (用于 TrajectoryTracking)
    │     └── depth_range                   │
    │                                       │
    ├── BoundsConfig ◄──────────────────────┘
    │     ├── margin_x, margin_y            compute_from_points(waypoints)
    │     ├── z_surface, z_seafloor
    │     └── x_bounds, y_bounds, z_bounds ────────┐
    │                                              │
    ├── TerrainConfig ◄────────────────────────────┤
    │     ├── preset                               │
    │     ├── seafloor_z                           │
    │     └── resolution ──────► Terrain ──────────┤
    │                               │              │
    ├── ObstacleConfig ◄────────────┴──────────────┤
    │     ├── preset                               │
    │     ├── count                                │
    │     └── placement ────────► Obstacles        │
    │                                              │
    └── OceanConfig                                │
          └── preset ──────────► Current           │
                                                   │
                                                   ▼
                                              GeneratedWorld
                                                   │
                                    ┌──────────────┼──────────────┐
                                    │              │              │
                              PathFollowing     Hover         Docking
                                    │              │              │
                              path.waypoints   hover_pos    docking_pos
                              WaypointManager  target_pos   docking_station
```

---

## 配置参数速查表

### 通用参数 (BaseAUVEnv)

| 参数 | 配置键 | 默认值 | 说明 |
|------|--------|--------|------|
| 步长 | `step_size` | 0.1 | 仿真时间步 (秒) |
| 最大步数 | `max_t_steps` | 2000 | 回合最大步数 |
| 最小奖励 | `min_reward` | -50.0 | 累积奖励下限 (截断) |
| 前视距离 | `la_dist` | 10.0 | 路径跟踪前视距离 |
| 巡航速度 | `cruise_speed` | 1.5 | 目标速度 (m/s) |

### 任务特定参数

| 任务 | 参数 | 配置键 | 默认值 |
|------|------|--------|--------|
| **PathFollowing** | 最大横向误差 | `max_cross_track_error` | 15.0 |
| | 目标阈值 | `goal_threshold` | 5.0 |
| | 航点接受半径 | `accept_rad` | 5.0 |
| **Hover** | 位置容差 | `position_tolerance` | 1.0 |
| | 保持���长 | `hold_duration` | 100 |
| | 最大位置误差 | `max_position_error` | 20.0 |
| **TrajectoryTracking** | 最大位置误差 | `max_position_error` | 10.0 |
| | 轨迹时长 | `trajectory_duration` | None |
| | 跟踪器 Kp | `trajectory_K_p` | 1.0 |
| | 跟踪器 Kd | `trajectory_K_d` | 2.0 |
| **Docking** | 对接距离 | `docking_distance` | 1.0 |
| | 对准阈值 | `alignment_threshold` | 10° |
| | 最大距离 | `max_distance` | 50.0 |
| **DataCollection** | 安全距离 | `safe_dist` | 10.0 |
| | 节点数 | `n_nodes` | 10 |
| | 采集半径 | `collection_radius` | 15.0 |
| | 最大采集次数 | `max_collections` | 5 |

---

## 潜在问题与建议

### 1. Bounds 计算一致性 ✅ 已修复

**问题**: 不同任务使用不同的 bounds 计算方法，但 WorldGenerator 统一使用 `compute_from_points()`

**修复**: WorldGenerator 现在根据 path.type 选择计算方法：
```python
if path_type == 'hover' and hover_position is not None:
    bounds.compute_from_center(hover_pos)
elif len(waypoints) == 2:
    bounds.compute_from_two_points(waypoints[0], waypoints[-1])
else:
    bounds.compute_from_points(waypoints)
```

### 2. DataCollectionEnv 边界获取 ✅ 已修复

**问题**: DataCollectionEnv 直接从 terrain 读取边界，而不是使用统一的 bounds

**修复**: 优先使用 `self.bounds`，回退到 `terrain`：
```python
if self.bounds is not None:
    self._x_min, self._x_max = self.bounds.x_bounds
    ...
elif self.terrain is not None:
    self._x_min = self.terrain.x_min
    ...
```

### 3. 初始位置与 Bounds 的关系 ✅ 已实现

**状态**: `_validate_initial_state()` 已确保初始位置在 `operational_z_range` 内，并检查与障碍物/地形的净空

### 4. 奖励权重标准化

**问题**: 各任务的奖励权重量级不一致

| 任务 | 主要奖励范围 |
|------|--------------|
| PathFollowing | ~1.0 |
| Hover | ~0.1 |
| DataCollection | ~40.0 |

**建议**: 统一奖励量级，便于超参数迁移

---

*文档生成日期: 2025-12-09*

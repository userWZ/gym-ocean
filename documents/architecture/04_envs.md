---
title: 任务环境模块
version: 4.0.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 任务环境模块

`envs/` 模块定义了 7 种 AUV 任务环境，所有环境继承自 `BaseAUVEnv`。

## 模块结构

```
envs/
├── base_env.py             # BaseAUVEnv 基类
├── path_following/         # 路径跟踪 (v2: ~14 维观测)
├── trajectory_tracking/    # 轨迹跟踪 (v2: ~24 维观测, LOS 制导)
├── terrain_following/      # 地形跟随 (v2: ~28 维观测)
├── hover/                  # 定点悬停
├── docking/                # 对接任务
├── data_collection/        # 数据采集
├── tidal_nav/              # 潮汐导航
├── components/             # 共享组件（按功能分子包）
│   ├── navigation/         # 运行时导航
│   │   ├── path_follower.py          # PathFollower (路径跟踪 LOS)
│   │   ├── path_progress_tracker.py  # PathProgressTracker (统一路径进度)
│   │   └── trajectory_tracker.py     # TrajectoryTracker (轨迹跟踪 LOS)
│   ├── generation/         # 路径/航点/轨迹生成
│   │   ├── path_generator.py         # PathGenerator
│   │   ├── waypoint_generator.py     # generate_waypoints 等
│   │   └── trajectory_generator.py   # Trajectory + generate_trajectory
│   ├── obstacles/          # 障碍物模型与生成
│   │   ├── models.py       # Obstacle, MovingObstacle, CapsuleObstacle, CylinderObstacle
│   │   └── generator.py    # ObstacleGenerator
│   ├── observation/        # FLS 传感器与观测归一化
│   │   ├── observation_utils.py       # 归一化工具
│   │   └── forward_looking_sonar.py   # ForwardLookingSonar, FLSConfig
│   ├── safety/             # 碰撞检测、终止、约束
│   │   ├── collision_detector.py     # CollisionDetector
│   │   ├── termination_tracker.py    # TerminationTracker
│   │   └── constraint_evaluator.py   # ConstraintEvaluator
│   ├── auto_thrust_controller.py
│   ├── energy_monitor.py
│   └── reward_calculator.py
└── wrappers/               # 环境包装器（SafeRL, ResidualRL, PINN）
```

---

## BaseAUVEnv（基类）

所有任务环境的公共基类，处理：
- 载具动力学更新
- 能量监控
- 洋流模拟与碰撞检测
- 回合生命周期管理

> **注意**：声纳感知（ForwardLookingSonar）由各子环境自行初始化和管理，不在 BaseAUVEnv 中统一处理。

### 状态向量

```python
state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]  # 12D

# position [x, y, z]: NED 坐标位置 (m)
# attitude [φ, θ, ψ]: 姿态角 (roll, pitch, yaw) (rad)
# linear_velocity [u, v, w]: 体坐标系线速度 (m/s)
# angular_velocity [p, q, r]: 体坐标系角速度 (rad/s)
```

### 动作空间

| 推力模式 | 动作维度 | 说明 |
|----------|----------|------|
| `manual` | 3 | [thrust, δs (pitch), δr (yaw)] |
| `auto` | 2 | [δs (pitch), δr (yaw)]，推力自动 |

### 生命周期方法

```python
class BaseAUVEnv:
    def reset(self, seed=None, options=None):
        # 1. 生成世界（地形、洋流）
        # 2. 重置载具状态
        # 3. _task_reset()（子环境生成路径/轨迹/障碍物）
        # 4. 返回首帧观测
        
    def step(self, action):
        # 1. 处理动作
        # 2. 更新障碍物、洋流
        # 3. 积分动力学
        # 4. 碰撞检测（CollisionDetector）
        # 5. _task_step()（子环境更新导航状态）
        # 6. _compute_reward()
        # 7. 判断终止/截断
```

### 子类扩展点

| 方法 | 职责 |
|------|------|
| `_initialize_vehicle_state()` | 初始化载具状态 |
| `_task_reset()` | 任务特定的 reset 逻辑（生成路径/轨迹、障碍物） |
| `_task_step()` | 任务特定的 step 逻辑（更新导航组件） |
| `_build_task_state()` | 构建任务状态字典 |
| `_get_observation()` | 构建观测向量 |
| `_compute_reward()` | 计算奖励 |
| `_is_terminated()` | 判断是否完成（成功） |
| `_is_truncated()` | 判断是否截断（失败） |

### 通用终止/截断条件

所有任务共享 `_check_base_truncation(state_dict)` 的通用截断逻辑：

| 截断条件 | 判断逻辑 | 配置来源 |
|----------|----------|----------|
| 数值不稳定 | `any(not isfinite(state_i))` | - |
| 碰撞 | `collided` 或 `seafloor_collision` | `vehicle.config.safety_radius` |
| 步数超限 | `k >= K_max` | `_max_steps` |
| 累积奖励过低 | `R_cum < R_min` | `_min_reward` |
| 姿态超限 | `\|roll\| > max_roll` 或 `\|pitch\| > max_pitch` | `task_config.extra` |

### 障碍物处理流程

障碍物完全由 `BaseAUVEnv` 统管：

1. **生成**：子环境在 `_task_reset()` 中调用 `self._generate_obstacles()`，根据 `task_config.obstacles` 用 `ObstacleGenerator` 生成
2. **更新**：每步 `step()` 中 `_update_moving_obstacles()` 驱动动态障碍物
3. **碰撞检测**：`CollisionDetector.check_collisions()` 检查球-球碰撞和海床碰撞
4. **结果传播**：`state_dict['collided']` → 奖励惩罚 + 终止判定

默认 `obstacles.count = 0`，即无障碍物，碰撞检测仅检查海床。

---

## 任务环境

### 符号约定

- 位置向量 `p = [x, y, z]`，NED 坐标系（z 为负）
- `e_ct` 为路径横向误差（cross-track error）
- `k` 为当前步数，`K_max` 为最大步数

### PathFollowingEnv v2（路径跟踪）

跟踪预设的 3D 路径到达目标点。使用 `PathProgressTracker` 统一管理进度和 LOS 制导，`ForwardLookingSonar`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~38 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 航向/俯仰误差 | 2 | LOS 制导后的 `heading_error`, `pitch_error` |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |

**奖励组件** (4 个): `tracking`, `waypoint_bonus`, `attitude`, `collision`

**终止条件**:
- 成功：PathProgressTracker 判定 `reached_goal`
- 失败：路径偏离 `|e_ct| > e_max`、航向偏离 > 135°、通用截断

---

### TrajectoryTrackingEnv v2（轨迹跟踪）

跟踪时间参数化的 3D 轨迹 `p_d(t)`。使用 `TrajectoryTracker`（LOS 制导）计算误差——`heading_error` / `pitch_error` 是相对于 LOS 修正方向，不是轨迹切线。`ForwardLookingSonar`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~48 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| 位置误差 | 3 | `(vehicle_pos - traj_pos(t)) / 20.0`，裁剪至 [-1, 1] |
| 速度误差 | 3 | `(vehicle_vel - traj_vel(t)) / 5.0`，裁剪至 [-1, 1] |
| 航向/俯仰误差 | 2 | LOS 制导后的误差（不是相对切线） |
| 时间进度 | 1 | `t / T` |
| 前方曲率 | 2 | 近/远处航向变化量 |
| 终点距离 | 1 | 归一化的到终点距离 |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |

**奖励组件** (5 个): `tracking`, `time_progress`, `attitude`, `completion`, `collision`

**轨迹生成**：由 `trajectory_generator.py` 提供解析参数方程轨迹（helix, figure8, lawnmower, sinusoidal, straight），直接定义 `position(t)` / `velocity(t)` / `acceleration(t)`，无离散航点中间表示。

**终止条件**:
- 成功：`trajectory.is_complete(t)`
- 失败：位置误差 > `max_position_error`、航向偏离 > 135°、通用截断

---

### TerrainFollowingEnv v2（地形跟随）

跟踪沿海底地形生成的路径，保持安全高度。使用 `PathProgressTracker` 统一管理进度和 LOS 制导，`ForwardLookingSonar`（terrain_profile 预设）通过射线步进感知前方地形。

**观测** (~34 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| 航向/俯仰误差 | 2 | LOS 制导后的误差 |
| FLS 距离 | 18 | ForwardLookingSonar 归一化距离读数（含地形 + 障碍物） |
| 绝对间隙 | 1 | 当前海床距离 |
| 速度误差 | 1 | 巡航速度误差 |

**奖励组件** (4 个): `tracking`, `clearance`, `waypoint_bonus`, `completion_bonus`

**终止条件**:
- 成功：PathProgressTracker 判定 `reached_goal`
- 失败：路径偏离、航向偏离 > 108°、通用截断

---

### HoverEnv（定点悬停）

在指定位置保持稳定悬停。使用 `ForwardLookingSonar`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~42 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 目标相对位置 | 3 | 归一化的目标方向 |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组件**: `position_tracking`, `attitude_stability`, `smoothness`, `energy`, `obstacle_avoidance`, `collision`, `success`

**终止条件**:
- 成功：连续稳定 `stable_steps >= hold_duration`
- 失败：位置误差过大、通用截断

---

### DockingEnv（对接任务）

接近并对接到目标站点。使用 `ForwardLookingSonar`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~45 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 对接站相对位置 | 3 | 归一化的对接站方向 |
| 接近方向 | 3 | 对接站接近方向向量 |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |
| 能量状态 | 3 | (若 `energy_enabled`) |

**终止条件**:
- 成功：`distance <= d_thresh` 且 `alignment <= θ_thresh`
- 失败：距离过远、通用截断

---

### DataCollectionEnv（数据采集）

访问多个数据采集点。使用 `ForwardLookingSonar`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~48 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |
| 能量状态 | 3 | (若 `energy_enabled`) |
| 任务状态 | 12 | 目标相对位置 + 归一化位置 + 地形距离 + 进度 + 溢出率 |

**终止条件**:
- 成功：`collection_count >= max_collections`
- 失败：越界、通用截断

---

## Components（共享组件）

### Navigation（导航）

路径跟踪和轨迹跟踪共享同一套 LOS 制导律，唯一的区别是参数化方式：

| 组件 | 参数化 | 用途 |
|------|--------|------|
| `PathFollower` | `path(u)` 弧长参数 | 路径跟踪 LOS 制导 |
| `PathProgressTracker` | `path(u)` + 单调进度 | 统一进度追踪 + LOS（替代了 PathFollower + WaypointManager） |
| `TrajectoryTracker` | `trajectory(t)` 时间参数 | 轨迹跟踪 LOS 制导 |

**LOS 制导律**（三者完全相同）：

```
desired_heading = path_heading + arctan2(-cross_track_error, lookahead_distance)
desired_pitch   = path_pitch   + arctan2(altitude_error, √(cross_track² + lookahead²))
heading_error   = ssa(vehicle_yaw - desired_heading)
pitch_error     = ssa(vehicle_pitch - desired_pitch)
```

### Generation（生成）

| 组件 | 说明 |
|------|------|
| `Trajectory` | 时间参数化轨迹数据类，由 `pos_fn/vel_fn/acc_fn` 解析定义 |
| `generate_trajectory()` | 根据配置生成 Trajectory（helix/figure8/lawnmower/sinusoidal/straight） |
| `PathGenerator` | 基于航点生成 QPMI 平滑路径 |
| `generate_waypoints()` | 生成路径跟踪航点 |
| `generate_terrain_following_waypoints()` | 生成贴地航点 |

### Obstacles（障碍物）

| 类 | 说明 |
|----|------|
| `Obstacle` | 静态球形障碍物（含 `ray_intersect` 方法） |
| `CapsuleObstacle` | 胶囊体障碍物（线段 + 半径，含 `ray_intersect`） |
| `CylinderObstacle` | 圆柱体障碍物（含 `ray_intersect`） |
| `MovingObstacle` | 动态障碍物，支持 STATIC/LINEAR/CIRCULAR/RANDOM_WALK/OSCILLATING/CURRENT_DRIFT/WAYPOINT_PATH |
| `ObstacleGenerator` | 根据配置生成障碍物，约束不与起点/目标重叠 |

### Safety（安全）

| 组件 | 说明 |
|------|------|
| `CollisionDetector` | 球-球碰撞 + 海床碰撞检测 |
| `TerminationTracker` | 终止原因追踪与记录 |
| `ConstraintEvaluator` | Safe RL 约束评估 |

### Observation（观测）

| 组件 | 说明 |
|------|------|
| `ForwardLookingSonar` | 前视声纳（FLS），通过射线投射检测地形和障碍物（球、胶囊、圆柱）|
| `FLSConfig` | FLS 配置，预设：`terrain_profile` / `obstacle_avoidance` / `combined` |
| `normalize_vehicle_state()` | 载具状态归一化到 [-1, 1] |
| `normalize_heading_errors()` | 航向/俯仰误差归一化 |
| `normalize_current_velocity()` | 洋流速度归一化 |
| `normalize_energy_state()` | 能量状态归一化 |

---

## Wrappers（环境包装器）

### SafeRLWrapper

```python
from gym_ocean.envs.wrappers import wrap_safe_rl
env = wrap_safe_rl(base_env)
obs, reward, terminated, truncated, info = env.step(action)
cost = info['cost']
```

### ResidualRLWrapper

```python
from gym_ocean.envs.wrappers import wrap_residual_rl
env = wrap_residual_rl(base_env, baseline_name='pid', mode='additive', residual_scale=0.3)
```

| 基线控制器 | 适用环境 | 类型 |
|------------|---------|------|
| `pid` | PathFollowing | PID |
| `los_pid` | TerrainFollowing | LOS + PID |
| `hover_pid` | Hover | 位置 PID |
| `hover_lqr` | Hover | LQR |
| `trajectory_tracking` | TrajectoryTracking | LOS 制导 |
| `docking_pid` | Docking | 两阶段 PID |

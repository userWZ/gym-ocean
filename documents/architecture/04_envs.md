---
title: 任务环境模块
version: 2.0.0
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
├── path_following/         # 路径跟踪
├── trajectory_tracking/    # 轨迹跟踪
├── terrain_following/      # 地形跟随
├── hover/                  # 定点悬停
├── docking/                # 对接任务
├── data_collection/        # 数据采集
├── tidal_nav/              # 潮汐导航
├── components/             # 共享组件
│   ├── obstacles.py        # Obstacle, MovingObstacle
│   ├── obstacle_generator.py # ObstacleGenerator
│   ├── sensor_system.py    # SensorSystem
│   ├── path_generator.py   # PathGenerator
│   ├── waypoint_generator.py # WaypointGenerator
│   ├── energy_monitor.py   # EnergyMonitor
│   ├── constraint_evaluator.py # ConstraintEvaluator
│   ├── collision_detector.py   # CollisionDetector
│   ├── navigation/         # 导航器
│   ├── reward_calculator.py
│   ├── termination_tracker.py
│   └── ...
└── wrappers/               # 环境包装器（SafeRL, ResidualRL, PINN）
```

> **障碍物在任务层**：`Obstacle`、`MovingObstacle`、`ObstacleGenerator` 已从 `environment/obstacles/` 迁移至 `envs/components/`，因为障碍物与任务（路径、航点）紧密相关。

---

## BaseAUVEnv（基类）

所有任务环境的公共基类，处理：
- 载具动力学更新
- 传感器与能量监控
- 洋流模拟与碰撞检测
- 回合生命周期管理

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
        """重置环境"""
        # 1. 生成世界（地形、障碍、洋流）
        # 2. 重置载具状态
        # 3. 调用 _task_reset()
        # 4. 返回首帧观测
        
    def step(self, action):
        """单步仿真"""
        # 1. 处理动作
        # 2. 更新障碍物、洋流
        # 3. 积分动力学
        # 4. 更新传感器、碰撞检测
        # 5. 调用 _task_step()
        # 6. 计算奖励
        # 7. 判断终止/截断
```

### 子类扩展点

| 方法 | 职责 |
|------|------|
| `_initialize_vehicle_state()` | 初始化载具状态 |
| `_task_reset()` | 任务特定的 reset 逻辑 |
| `_task_step()` | 任务特定的 step 逻辑 |
| `_build_task_state()` | 构建任务状态字典 |
| `_get_observation()` | 构建观测向量 |
| `_is_terminated()` | 判断是否完成 |
| `_is_truncated()` | 判断是否截断 |

### 通用终止/截断条件

所有任务都共享 BaseAUVEnv 的通用截断逻辑（通过 `_check_base_truncation(state_dict)` 统一检查）：

| 截断条件 | 判断逻辑 | 配置来源 |
|----------|----------|----------|
| 数值不稳定 | `any(not isfinite(state_i))` | - |
| 碰撞 | `collided` 或 `seafloor_collision` | `vehicle.config.safety_radius` |
| 步数超限 | `k >= K_max` | `_max_steps` |
| 累积奖励过低 | `R_cum < R_min` | `_min_reward` |
| 姿态超限 | `|roll| > max_roll` 或 `|pitch| > max_pitch` | `task_config.extra.max_roll/max_pitch` |

**碰撞检测**由 `CollisionDetector` 统一处理：
- 使用 `vehicle.config.safety_radius`（默认 1.0m）作为碰撞阈值
- 检查障碍物碰撞（球-球检测）和海底碰撞（地形间隙检测）
- 各子环境无需单独实现碰撞检测，自动继承基类逻辑

---

## 任务环境

### 符号约定

- 位置向量 `p = [x, y, z]`，NED 坐标系（z 为负）
- 欧氏距离 `||a|| = sqrt(a_x^2 + a_y^2 + a_z^2)`
- `U(a, b)` 表示在区间 `[a, b]` 上均匀采样
- `w_i` 为第 i 个航点，`r_acc` 为航点接受半径
- `e_ct` 为路径横向误差（cross-track error）
- `k` 为当前步数，`K_max` 为最大步数
- `R_cum` 为累积奖励，`R_min` 为最低奖励阈值

### PathFollowingEnv（路径跟踪）

跟踪预设的 3D 路径到达目标点。

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import Config

config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config)
```

**观测** (默认 242 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 航向/俯仰误差 | 2 | `heading_error`, `pitch_error` (来自 PathFollower) |
| 声纳 | 225 | 15×15 波束归一化距离 |
| 能量状态 | 3 | 若 `energy_enabled` |

**奖励组件**: `tracking`, `obstacle_avoidance`, `roll_stability`, `energy`

**起始条件**:
- 若未显式提供航点，PathGenerator 按边界生成起点 `w0`：
  `x0 = x_min + 10 + 0.1 * spread`，
  `y0 = y_center + U(-0.15 * (y_max - y_min), 0.15 * (y_max - y_min))`，
  `z0 = (depth_min + depth_max) / 2`
- 若显式提供航点，则 `w0` 为配置中的首航点
- 初始位置：`p0 = w0 + [Δx, Δy, Δz]`，其中 `Δx ~ U(-5, 5)`，`Δy ~ U(-5, 5)`，`Δz ~ U(-2, 2)`
- 初始航向：
  `ψ0 = atan2(w1_y - w0_y, w1_x - w0_x) + U(-π/4, π/4)`；
  若仅有一个航点，则 `ψ0 ~ U(-π, π)`
- 初始前向速度：`u0 = 0.5`

**终止条件**:
- 成功终止：航点依次通过，满足 `||p - w_i|| < r_acc` 则航点索引前移；当所有航点均通过时 `reached_goal = True`
- 失败截断：
  - 路径偏离：`|e_ct| > e_max`（`e_max = max_cross_track_error`）
  - 涡流危险区：存在涡流 `i` 使 `||p_xy - c_i|| < ρ_v * R_i`
    （`p_xy = [x, y]`，`c_i` 为涡流中心，`R_i` 为涡流半径，`ρ_v` 为 `vortex_min_distance_ratio`）
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

### TrajectoryTrackingEnv（轨迹跟踪）

跟踪带有时间约束的参考轨迹。

```python
from gym_ocean.envs import TrajectoryTrackingEnv

env = TrajectoryTrackingEnv(env_config=config)
```

**特点**: 除了空间位置，还需要满足时间约束

**观测** (默认 244 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 轨迹参考相对位置 | 3 | `(ref_pos - vehicle_pos) / max_position_error`，裁剪至 [-1, 1] |
| 归一化进度 | 1 | trajectory 模式: `t/T`；waypoint 模式: `step/max_steps` |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 声纳 | 225 | 15×15 波束归一化距离 |
| 能量状态 | 3 | 若 `energy_enabled` |

**起始条件**:
- 初始位置：
  - 若提供轨迹 `trajectory`，则 `p0 = trajectory(0)`
  - 否则若已生成航点，则 `p0 = w0`
  - 否则 `p0 = [0, 0, -10]`
- 地形约束：若存在海底，则 `p0_z = max(p0_z, z_seafloor(x0, y0) + 3)`
- 边界约束：`p0_z = clip(p0_z, z_min, z_max)`
- 初始航向：`ψ0 ~ U(-π, π)`；初始前向速度：`u0 = 0.5`

**终止条件**:
- 成功终止：若轨迹对象实现 `is_complete(t)`，则当 `trajectory.is_complete(t) = True` 时终止
- 失败截断：
  - 位置误差过大：`||e_p|| > e_max`（`e_p = position_error`，`e_max = max_position_error`）
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

### TerrainFollowingEnv（地形跟随）

跟踪沿海底地形生成的路径，保持安全高度。

```python
from gym_ocean.envs import TerrainFollowingEnv

config = Config.from_yaml('terrain_following/beginner')
env = TerrainFollowingEnv(env_config=config)
```

**特点**: 路径根据海底地形生成，保持指定间隙

**观测**: 载具状态 + 地形高度 + 路径误差

**起始条件**:
- 贴地路径由 `generate_terrain_following_waypoints` 生成，起点与边界相关：
  `x0 = x_min + 10 + 0.1 * spread`，
  `y0 = y_center + U(-0.15 * (y_max - y_min), 0.15 * (y_max - y_min))`
- 初始位置：`p0 = w0 + [Δx, Δy, Δz]`，其中 `Δx ~ U(-5, 5)`，`Δy ~ U(-5, 5)`，`Δz ~ U(-2, 2)`
- 初始航向：
  `ψ0 = atan2(w1_y - w0_y, w1_x - w0_x) + U(-π/4, π/4)`；
  若仅有一个航点，则 `ψ0 ~ U(-π, π)`
- 初始前向速度：`u0 = 0.5`

**终止条件**:
- 成功终止：
  - 航点依次通过，满足 `||p - w_i|| < r_acc` 则航点索引前移；当所有航点均通过时 `reached_goal = True`
  - 备用条件：`goal_distance < goal_threshold`
- 失败截断：
  - 路径偏离：`|e_ct| > e_max`（`e_max = max_cross_track_error`）
  - 航向偏离：热身期（前 200 步）后，若 `|heading_error| > 0.6π`（约 108°）则视为反向行驶
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

### HoverEnv（定点悬停）

在指定位置保持稳定悬停。

```python
from gym_ocean.envs import HoverEnv
from gym_ocean.config import Config, HoverTaskConfig

config = Config(
    task='hover',
    task_config=HoverTaskConfig(spawn_center=[50, 50, -20]),
)
env = HoverEnv(env_config=config)
```

**观测** (默认 243 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 目标相对位置 | 3 | `(target_pos - vehicle_pos) / 50.0`，裁剪至 [-1, 1] |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 声纳 | 225 | 15×15 波束归一化距离 |
| 能量状态 | 3 | 若 `energy_enabled` |

**奖励组件**: `position_tracking`, `attitude_stability`, `smoothness`, `energy`, `obstacle_avoidance`, `collision`, `success`

**起始条件**:
- 目标中心 `c` 的来源：
  - 若配置 `spawn_center`，取 `c = spawn_center`
  - 否则若配置 `hover_position`，取 `c = hover_position`
  - 否则 `c = [0, 0, -10]`
- 若 `spawn_radius > 0`：
  - 方向向量 `v = d / ||d||`，`d ~ N(0, I)`
  - 半径 `r ~ U(0, spawn_radius)`
  - 目标位置 `p_target = c + r * v`
  - 否则 `p_target = c`
- 地形/边界约束：
  - `p_target_z >= z_seafloor(x, y) + 3`
  - `p_target_z = clip(p_target_z, z_min, z_max)`
- 初始位置：`p0 = p_target`，初始速度为 0

**终止条件**:
- 成功终止：连续稳定步数满足 `stable_steps >= hold_duration`
  - 稳定判据：`||p - p_target|| <= position_tolerance`
- 失败截断：
  - 位置误差过大：`position_error > max_position_error`
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

### DockingEnv（对接任务）

接近并对接到目标站点。

```python
from gym_ocean.envs import DockingEnv
from gym_ocean.config import Config, DockingTaskConfig

config = Config(
    task='docking',
    task_config=DockingTaskConfig(
        docking_position=[100, 100, -30],
    ),
)
env = DockingEnv(env_config=config)
```

**观测** (默认 246 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 对接站相对位置 | 3 | `(dock_pos - vehicle_pos) / max_distance`，裁剪至 [-1, 1] |
| 接近方向 | 3 | 对接站 approach_direction 单位向量 |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 声纳 | 225 | 15×15 波束归一化距离 |
| 能量状态 | 3 | 若 `energy_enabled` |

**起始条件**:
- 对接站位置 `p_dock`：
  - 若外部传入 `docking_position`，则直接使用
  - 若启用随机化，则 `x ~ U(x_min, x_max)`，`y ~ U(y_min, y_max)`，`z ~ U(z_min, z_max)`
  - 否则若存在路径航点，则 `p_dock = w_last`，否则 `p_dock = [0, 0, 0]`
- 进港方向 `a`：
  - 固定方向：`a = fixed_direction`
  - 水平随机：`a = [cosθ, sinθ, 0]`，`θ ~ U(0, 2π)`
  - 3D 随机：`yaw ~ U(0, 2π)`，`pitch ~ U(pitch_min, pitch_max)`
    `a = [cos(yaw)cos(pitch), sin(yaw)cos(pitch), sin(pitch)]`
- 初始位置：
  - 距离 `d ~ U(20, 40)`，横向偏移 `δ ~ U(-10, 10)`
  - 垂直向量 `n = [-a_y, a_x, 0] / ||[-a_y, a_x, 0]||`（若 `a_xy = 0`，则 `n = [1, 0, 0]`）
  - `p0 = p_dock - a * d + n * δ`
- 初始航向：`ψ0 ~ U(-π, π)`；初始前向速度：`u0 = 0.5`

**终止条件**:
- 成功终止：`distance <= d_thresh` 且 `alignment <= θ_thresh`
  - `distance = ||p - p_dock||`
  - 方向误差：
    `d_vec = p_dock - p`，
    `desired_heading = atan2(d_vec_y, d_vec_x)`，
    `desired_pitch = atan2(-d_vec_z, ||d_vec_xy||)`
  - `alignment = max(|ssa(heading - desired_heading)|, |ssa(pitch - desired_pitch)|)`
- 失败截断：
  - 距离过远：`distance > max_distance`
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

### DataCollectionEnv（数据采集）

访问多个数据采集点。

```python
from gym_ocean.envs import DataCollectionEnv

env = DataCollectionEnv(env_config=config)
```

**观测**: 载具状态 + 已访问点 + 下一目标点

**奖励组件**: `collection_progress`, `coverage`, `energy`

**起始条件**:
- 初始位置（使用边界与安全距离）：
  - `x ~ U(x_min + safe_dist, x_max - safe_dist)`
  - `y ~ U(y_min + safe_dist, y_max - safe_dist)`
  - 若有地形：`z = z_seafloor(x, y) + U(10, 25)`
  - 否则：`z = z_min + U(15, 0.5 * |z_min|)`
- 初始航向：`ψ0 ~ U(-π, π)`；初始前向速度：`u0 = 0.5`

**终止条件**:
- 成功终止：`collection_count >= max_collections`
- 失败截断：
  - 越界：`x < x_min` 或 `x > x_max` 或 `y < y_min` 或 `y > y_max`
  - 通用截断：碰撞、步数超限、累积奖励过低、姿态超限（由 `_check_base_truncation` 统一处理）

---

## Components（共享组件）

### Obstacles（障碍物）

从 `environment/obstacles/` 迁移到 `envs/components/`，在 `BaseAUVEnv._task_reset()` 阶段由各子环境调用 `_generate_obstacles()` 生成。

```python
from gym_ocean.envs.components import (
    Obstacle, MovingObstacle, MovementPattern,
    ObstacleGenerator,
)
```

#### 障碍物类型

| 类 | 说明 |
|----|------|
| `Obstacle` | 静态球形障碍物 |
| `MovingObstacle` | 动态障碍物，支持多种运动模式 |

#### 运动模式 (MovementPattern)

| 模式 | 说明 |
|------|------|
| `STATIC` | 静态 |
| `LINEAR` | 直线运动 |
| `CIRCULAR` | 圆周运动 |
| `RANDOM_WALK` | 随机游走 |
| `OSCILLATING` | 振荡运动 |
| `CURRENT_DRIFT` | 随洋流漂移 |
| `WAYPOINT_PATH` | 沿航点路径运动 |

#### ObstacleGenerator

```python
generator = ObstacleGenerator()
obstacles = generator.generate(
    config=obstacle_config,
    path=path,
    waypoints=waypoints,
    bounds=bounds,
    terrain=terrain,
)
```

生成约束：不与起点/目标重叠、障碍物间最小间距、不穿透地形。

### Navigation（导航器）

```python
from gym_ocean.envs.components import (
    PathFollower,      # LOS 路径跟踪
    WaypointManager,   # 航点管理
    TrajectoryTracker, # 时间轨迹跟踪
)
```

### RewardCalculator（奖励计算）

```python
from gym_ocean.envs.components import RewardCalculator

calculator = RewardCalculator(enabled_rewards, reward_weights)
reward = calculator.compute(state_dict, action)
```

### TerminationTracker（终止检测）

```python
from gym_ocean.envs.components import TerminationTracker

tracker = TerminationTracker(config)
terminated, reason = tracker.check(state_dict)
```

### SensorSystem（传感器系统）

```python
from gym_ocean.envs.components import SensorSystem

sensors = SensorSystem(sonar_config)
sensors.update(position, terrain, obstacles)
sonar_data = sensors.get_sonar_data()
```

### AutoThrustController（自动推力）

```python
from gym_ocean.envs.components import AutoThrustController

controller = AutoThrustController(Kp, Ki, target_speed)
thrust = controller.compute(current_speed, dt)
```

---

## Wrappers（环境包装器）

### SafeRLWrapper

用于安全强化学习，添加约束信息。

```python
from gym_ocean.envs.wrappers import SafeRLWrapper, wrap_safe_rl

# 使用包装函数
env = wrap_safe_rl(base_env)

# 或直接包装
env = SafeRLWrapper(base_env)

# step 返回值包含 cost
obs, reward, terminated, truncated, info = env.step(action)
cost = info['cost']  # 约束违反成本
```

### ResidualRLWrapper

用于残差强化学习，将经典控制器与 RL 智能体融合。

```python
from gym_ocean.envs.wrappers import wrap_residual_rl

# 加法残差模式: action = baseline + scale * rl_residual
env = wrap_residual_rl(base_env, baseline_name='pid', mode='additive',
                       residual_scale=0.3)

# 自适应融合模式: action = g(s) * rl + (1-g(s)) * baseline
env = wrap_residual_rl(base_env, baseline_name='pid', mode='adaptive')
```

**观测增强**: 包装后的观测空间会增加基线动作维度（3 维），以便 RL 智能体感知基线控制器的输出。

**支持的基线控制器**:

| 名称 | 适用环境 | 控制器类型 |
|------|---------|-----------|
| `pid` | PathFollowing | PID (航向+俯仰+速度) |
| `los_pid` | TerrainFollowing | LOS + PID + 高度保持 |
| `hover_pid` | Hover | 位置 PID |
| `hover_lqr` | Hover | LQR 最优控制 |
| `trajectory_tracking` | TrajectoryTracking | PD 跟踪器 |
| `docking_pid` | Docking | 两阶段 PID (接近+对准) |

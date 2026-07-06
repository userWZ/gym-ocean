---
title: 任务环境模块
version: 5.3.0
created: 2025-12-17
updated: 2026-04-19
author: Gym-Ocean Team
status: published
---

# 任务环境模块

`envs/` 模块定义了 10 种 AUV 任务环境，所有环境继承自 `BaseAUVEnv`。

## 模块结构

```
envs/
├── base_env.py             # BaseAUVEnv 基类
├── path_following/         # 路径跟踪 (v2: ~38 维观测)
├── trajectory_tracking/    # 轨迹跟踪 (v2: ~24 维观测, LOS 制导)
├── terrain_following/      # 地形跟随 (v2: ~28 维观测)
├── hover/                  # 定点悬停
├── docking/                # 对接任务
├── data_collection/        # 数据采集
├── tidal_nav/              # 潮汐导航
├── waypoint_nav/           # 航点导航
├── depth_tracking/         # 深度跟踪
├── target_tracking/        # 动态目标追踪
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
│   ├── observation/        # 传感器与观测归一化
│   │   ├── observation_utils.py       # 归一化工具
│   │   ├── forward_looking_sonar.py   # FLS, FLSConfig
│   │   ├── dvl.py                     # DVL, DVLConfig（多普勒速度计）
│   │   └── usbl.py                    # USBL, USBLConfig（超短基线声学定位）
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

> **注意**：声纳感知（FLS）由各子环境自行初始化和管理，不在 BaseAUVEnv 中统一处理。

### 统一 `info` Contract

`BaseAUVEnv` 统一组织 `reset()` / `step()` 的 `info`，研究代码应优先消费以下顶层键：

| 键 | 含义 |
|----|------|
| `task_name` | 当前任务名 |
| `task` | reset 阶段生成的任务元信息 |
| `episode` | 回合摘要 |
| `termination` | 统一终止原因与详细信息 |
| `reward_terms` | 奖励分解 |
| `cost_terms` | 约束成本分解 |
| `task_metrics` | 任务过程指标 |
| `safety_metrics` | 安全相关指标 |

自 `v0.4.0` 起，不再保留旧版顶层字段；研究代码应直接使用以上统一 contract。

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
        # 2. _task_reset()（子环境生成路径/轨迹/目标等任务场景）
        # 3. 基类统一生成障碍物
        # 4. 重置载具状态
        # 5. 返回首帧观测
        
    def step(self, action):
        # 1. 处理动作
        # 2. 更新障碍物、洋流
        # 3. 积分动力学
        # 4. 碰撞检测（CollisionDetector）
        # 5. _update_task()（子环境更新导航状态并返回任务状态字典）
        # 6. _compute_reward()
        # 7. 判断终止/截断
```

### 随机种子语义

`BaseAUVEnv` 统一管理 Gymnasium 随机流。推荐训练入口只传入一次 master seed：显式
`env.reset(seed=...)` 会重置主随机流；配置中的 `task_config.seed` / `env.seed` 只作为首次
无参 `reset()` 的默认 master seed。后续 `reset()` 不会反复读取配置 seed，而是沿用并推进
`self.np_random`。

每个回合会从主随机流确定一个 episode seed 根，并为地形、洋流、DVL 等组件派生独立
seed，避免组件内部随机数消耗互相影响。环境不应通过全局 `np.random.seed()` 控制随机性。

### 子类扩展点

| 方法 | 职责 |
|------|------|
| `_initialize_vehicle_state()` | 初始化载具状态 |
| `_task_reset()` | 任务特定的 reset 逻辑（生成路径/轨迹、目标等任务场景） |
| `_update_task()` | 任务特定的 step 逻辑：更新导航组件并返回任务状态字典（须含 `progress`） |
| `_build_task_observation()` | 构建任务特定观测片段 |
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
| 姿态超限 | `\|roll\| > max_roll` 或 `\|pitch\| > max_pitch` | `task_config.extra` |

### 障碍物处理流程

障碍物完全由 `BaseAUVEnv` 统管：

1. **生成**：子环境先在 `_task_reset()` 中准备路径、航点、目标等任务场景；随后基类 `reset()` 统一调用 `self._generate_obstacles()`，根据 `task_config.obstacles` 用 `ObstacleGenerator` 生成
2. **更新**：每步 `step()` 中 `_update_moving_obstacles()` 驱动动态障碍物
3. **碰撞检测**：`CollisionDetector.check_collisions()` 检查球-球碰撞和海床碰撞
4. **结果传播**：`state_dict['collided']` → 奖励惩罚 + 终止判定

`_generate_obstacles()` 会优先读取 `waypoints`，其次回退到 `_waypoints`，最后再尝试 `path.waypoints`，以兼容不同任务环境的场景表示。

默认 `obstacles.count = 0`，即无障碍物，碰撞检测仅检查海床。

---

## 任务环境

### 符号约定

- 位置向量 `p = [x, y, z]`，NED 坐标系（z 为负）
- `e_ct` 为路径横向误差（cross-track error）
- `k` 为当前步数，`K_max` 为最大步数

### PathFollowingEnv v2（路径跟踪）

跟踪预设的 3D 路径到达目标点。使用 `PathProgressTracker` 统一管理进度和 LOS 制导，`FLS`（obstacle_avoidance 预设）提供障碍物感知。

**观测**:

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | 当前位置的洋流 (若 `observe_current`) |
| 路径任务状态 | 6 | `cross_track_error`, `altitude_error`, `heading_error`, `pitch_error`, `progress_ratio`, `goal_distance` |
| FLS 距离 | 24 | FLS 归一化距离读数 |

**奖励组件**: `tracking`, `waypoint_bonus`, `control_quality`, `motion_stability`, `collision`

**终止条件**:
- 成功：`progress_complete` 且 `goal_distance <= goal_threshold`，并且没有碰撞、hard cross-track 或姿态硬失败。
- 失败：路径偏离 `|e_ct| > e_max`、碰撞、步数上限、姿态超限或数值异常等通用截断。

---

### TrajectoryTrackingEnv v2（轨迹跟踪）

跟踪时间参数化的 3D 轨迹 `p_d(t)`。使用 `TrajectoryTracker`（LOS 制导）计算误差——`heading_error` / `pitch_error` 是相对于 LOS 修正方向，不是轨迹切线。`FLS`（obstacle_avoidance 预设）提供障碍物感知。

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
| FLS 距离 | 24 | FLS 归一化距离读数 |

**奖励组件** (5 个): `tracking`, `time_progress`, `attitude`, `completion`, `collision`

**轨迹生成**：由 `trajectory_generator.py` 提供解析参数方程轨迹（helix, figure8, lawnmower, sinusoidal, straight），直接定义 `position(t)` / `velocity(t)` / `acceleration(t)`，无离散航点中间表示。

**终止条件**:
- 成功：`trajectory.is_complete(t)`
- 失败：位置误差 > `max_position_error`、航向偏离 > 135°、通用截断

---

### TerrainFollowingEnv v2（地形跟随）

跟踪沿海底地形生成的路径，保持安全高度。使用 `PathProgressTracker` 统一管理进度和 LOS 制导，`FLS`（terrain_profile 预设）通过射线步进感知前方地形。

**观测** (~34 维，DVL 开启时 +4):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| 航向/俯仰误差 | 2 | LOS 制导后的误差 |
| FLS 距离 | 18 | FLS 归一化距离读数（含地形 + 障碍物） |
| 净空误差 | 1 | clearance error |
| 绝对净空高度 | 1 | 当前海床距离 |
| DVL 速度+高度 | 4 | body-frame 速度(3) + 归一化 altitude(1)（若 `enable_dvl`） |

**奖励组件** (4 个): `tracking`, `clearance`, `waypoint_bonus`, `completion_bonus`

**终止条件**:
- 成功：PathProgressTracker 判定 `reached_goal`
- 失败：路径偏离、航向偏离 > 108°、通用截断

---

### HoverEnv（定点悬停）

在指定位置保持稳定悬停。使用 `FLS`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~42 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 目标相对位置 | 3 | 归一化的目标方向 |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | FLS 归一化距离读数 |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组件**: `position_tracking`, `attitude_stability`, `smoothness`, `energy`, `obstacle_avoidance`, `collision`, `success`

**终止条件**:
- 成功：连续稳定 `stable_steps >= hold_duration`
- 失败：位置误差过大、通用截断

---

### DockingEnv（对接任务 v3）

接近并对接到漏斗形目标站。v3 引入了**漏斗几何对接质量评估**和**接触速度约束**，参考 Palomeras & Ridao (2024) 和 Esteba et al. (2021) 的设计。

使用 `USBL` 声学定位 + 可选 `FLS`（obstacle_avoidance 预设）。

**观测** (~22D without FLS, ~46D with FLS):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的线速度 + 姿态 + 角速度 |
| 声学信标 | 4 | USBL: range + azimuth + elevation + quality |
| 接近速度 | 2 | 纵向速度 + 横向速度 |
| 走廊偏差 | 1 | 偏离进近锥角度 |
| 归一化距离 | 1 | distance / max_distance |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | (若 `enable_fls`) |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组成**:

| 组件 | 类型 | 说明 |
|------|------|------|
| distance | 密集引导 | 基于势函数的距离递减引导 |
| alignment | 近距惩罚 | 指数加权的对准误差惩罚 |
| speed | 速度管理 | 近距减速至 `max_contact_velocity` |
| corridor | 走廊奖励 | 保持在进近锥内 |
| collision | 终止惩罚 | 碰撞（地形/障碍物） |
| contact | 终止奖励 | **漏斗几何质量 × 速度合规度**（替代旧的固定 docked 奖金） |

**漏斗几何质量 g** (Esteba et al. 2021):
- `g = 1`: 完美入射（沿中轴线、无横向偏移）
- `0 < g ≤ 1`: 成功但非最优入射
- `g ≤ 0`: 入射失败（角度/偏移过大）
- 超速接触时额外扣分

**终止条件**:
- 成功 (terminated): `distance ≤ d_thresh` 且 `alignment ≤ θ_thresh` 且 `speed ≤ max_contact_velocity`
- 超速对接 (truncated): 进入对接区域但速度过快
- 失败 (truncated): 距离过远、超时、通用截断

**关键配置**:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_contact_velocity` | 0.3 m/s | 允许的最大接触速度 |
| `funnel.half_length` | 2.0 m | 漏斗纵深半长 |
| `funnel.half_width` | 0.5 m | 漏斗入口半宽 |
| `difficulty` | medium | easy/medium/hard 影响初始化距离和角度 |

---

### TargetTrackingEnv（动态目标追踪）

追踪一个独立运动的动态目标，而不是跟踪预先给定的路径或时间参数化轨迹。目标状态由环境内部更新，默认使用 `USBL` 提供相对距离/方位/俯仰测量，可选叠加 `FLS` 进行障碍物感知。

**观测** (~49 维，FLS 关闭时约 25 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| USBL 测量 | 4 | `range`, `azimuth`, `elevation`, `quality` |
| 相对速度 | 3 | 目标相对载具的 body-frame 速度 |
| 距离误差 | 1 | `(distance - target_distance) / tolerance` |
| 闭合速度 | 1 | 目标相对径向速度 |
| 稳定追踪进度 | 1 | `stable_steps / hold_duration` |
| FLS 距离 | 24 | FLS 归一化距离读数（若 `enable_fls`） |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组件** (8 个): `range_tracking`, `bearing_alignment`, `speed_matching`, `visibility`, `smoothness`, `energy`, `collision`, `success`

**终止条件**:
- 成功：连续稳定追踪 `stable_steps >= hold_duration`
- 失败：目标距离超出 `max_distance`、目标丢失步数超限、与目标/障碍物/海底碰撞、通用截断

---

### DataCollectionEnv（数据采集）

访问多个数据采集点。使用 `FLS`（obstacle_avoidance 预设）提供障碍物感知。

**观测** (~48 维):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 洋流速度 | 3 | (若 `observe_current`) |
| FLS 距离 | 24 | FLS 归一化距离读数 |
| 能量状态 | 3 | (若 `energy_enabled`) |
| 任务状态 | 12 | 目标相对位置 + 归一化位置 + 地形距离 + 进度 + 溢出率 |

**终止条件**:
- 成功：`collection_count >= max_collections`
- 失败：越界、通用截断

---

### TidalNavEnv（潮汐导航）

在潮流场中从随机起点导航至随机目标点。支持 PINN 感知模式（机载 PINN 估计洋流）和全知模式（直接读取真实洋流）。

**观测** (~18 维，DVL 开启时 +3):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 目标方向+距离 | 3 | NED xy 方向单位向量 + 归一化目标距离 |
| FLS 距离 | 24 | FLS 归一化距离读数（若 `enable_fls`） |
| DVL 速度 | 3 | body-frame water-track 速度（若 `enable_dvl`） |
| 洋流速度 | 3 | PINN 预测或全知洋流 (若 `observe_current`) |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组件** (5 个): `progress`, `energy_efficiency`, `smoothness`, `collision`, `success`

- `progress`：步差分距离 + 时间惩罚，密集信号
- `energy_efficiency`：AUV 速度与洋流在目标方向的分量，鼓励借流
- `smoothness`：动作变化量惩罚
- `collision`：碰撞/海床碰撞惩罚
- `success`：到达目标额外奖励（由 `success_bonus` 配置）

**任务参数**（`TidalNavTaskConfig`）:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `goal_threshold` | 12.0 m | 到达判定半径 |
| `max_goal_distance` | 200.0 m | 距离归一化参考值 |
| `spawn_distance_range` | [40, 100] m | 起点与目标点的距离范围 |

**终止条件**:
- 成功：`goal_distance <= goal_threshold`
- 失败：碰撞、姿态超限、步数超限、累积奖励过低

**配置文件**: `gym_ocean/config/tidal_nav/default.yaml`

---

### WaypointNavEnv（航点导航）

AUV 依次自主到达 N 个随机生成的 3D 航点。与 PathFollowingEnv 不同，不走 QPMI 平滑路径，而是直接点到点导航，适合作为纯导航能力的 benchmark。

**观测** (~20 维，DVL 开启时 +3):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 当前航点方向+距离 | 3 | NED xy 方向 + 归一化距离 |
| 航点进度 | 2 | 完成比例 + 剩余比例 |
| FLS 距离 | 24 | FLS 归一化距离读数（若 `enable_fls`） |
| DVL 速度 | 3 | body-frame water-track 速度（若 `enable_dvl`） |
| 洋流速度 | 3 | (若 `observe_current`) |
| 能量状态 | 3 | (若 `energy_enabled`) |

**奖励组件** (5 个): `progress`, `waypoint_bonus`, `smoothness`, `collision`, `success`

- `progress`：步差分距离 + 时间惩罚
- `waypoint_bonus`：到达每个航点的固定奖励
- `smoothness`：动作变化量惩罚
- `collision`：碰撞惩罚
- `success`：全部航点到达的额外奖励

**任务参数**（`WaypointNavTaskConfig`）:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_waypoints` | 5 | 航点数量（含起点） |
| `waypoint_threshold` | 10.0 m | 到达判定半径 |
| `max_leg_distance` | 150.0 m | 单段最大距离（归一化参考） |
| `leg_distance_range` | [30, 80] m | 相邻航点距离范围 |
| `depth_range` | [-50, -5] m | 航点深度范围 |

**终止条件**:
- 成功：全部航点到达
- 失败：碰撞、姿态超限、步数超限、累积奖励过低

**配置文件**: `gym_ocean/config/waypoint_nav/default.yaml`

---

### DepthTrackingEnv（深度跟踪）

AUV 跟踪时变深度剖面（或保持恒定深度），聚焦垂直通道控制能力。是所有任务中最简洁的单通道 benchmark，适合作为控制算法调试的入门级任务。

**支持三种深度剖面**:

| 模式 | 行为 | 典型应用 |
|------|------|----------|
| `constant` | 保持固定深度 | 深度保持 (Depth Keeping) |
| `sinusoidal` | 正弦周期升降 | Yo-Yo 剖面采样 |
| `step` | 随机阶跃深度变化 | 响应速度测试 |

**观测** (~11-18 维，DVL 开启时 +4):

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 归一化的位姿与速度 |
| 深度误差 | 1 | (当前深度 - 目标深度) / max_error，裁剪至 [-1, 1] |
| 目标深度变化率 | 1 | 目标深度时间导数（constant 模式为 0） |
| FLS 距离 | n | FLS 归一化距离读数（若 `enable_fls`） |
| DVL 速度+高度 | 4 | body-frame 速度(3) + 归一化 altitude(1)（若 `enable_dvl`） |
| 洋流速度 | 3 | (若 `observe_current`) |

**奖励组件** (4 个): `depth_tracking`, `pitch_stability`, `smoothness`, `collision`, `success`

- `depth_tracking`：高斯核 exp(-e²/2σ²)，误差为 0 时奖励 = 1
- `pitch_stability`：小俯仰角得高分
- `smoothness`：动作变化量惩罚
- `collision`：碰撞惩罚
- `success`：深度误差 < 1m 时额外奖励

**任务参数**（`DepthTrackingTaskConfig`）:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `profile` | sinusoidal | 深度剖面类型 |
| `depth_range` | [-40, -5] m | 目标深度范围 |
| `amplitude` | 10.0 m | sinusoidal 振幅 |
| `period_steps` | 800 | sinusoidal 周期 |
| `max_depth_error` | 8.0 m | 截断阈值 |
| `hold_duration` | 100 | constant 模式成功需保持步数 |

**终止条件**:
- 成功（constant 模式）：连续 `hold_duration` 步误差 < 1m
- 失败：深度误差 > `max_depth_error`、碰撞、步数超限

**配置文件**: `gym_ocean/config/depth_tracking/default.yaml`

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

### Observation（观测与传感器）

#### 统一传感器架构

所有传感器配置继承自 `BaseSensorConfig`，共享统一的 `from_dict()` + 预设注册机制：

```python
from gym_ocean.envs.components.observation import BaseSensorConfig

class MyConfig(BaseSensorConfig):
    _PRESETS = {'no_noise': 'no_noise', 'default': 'default'}

    @classmethod
    def no_noise(cls): return cls(noise=0.0)
```

**统一接口约定**：

| 约定 | 说明 |
|------|------|
| `Config.from_dict({'preset': '...', ...})` | 从字典构建，preset 分派到预设类方法，剩余 key 覆盖字段 |
| `Config._PRESETS` | `ClassVar[Dict]`，key 为 preset 名，value 为类方法名 |
| `Sensor.observation_size` | 属性，返回该传感器输出的观测维度 |
| `Sensor.to_observation(...)` | 方法，返回归一化的扁平 float32 向量 |
| `Sensor.reset()` | 重置传感器内部状态 |
| `enable_xxx` | 开关在环境层（`task_config.enable_fls` / `enable_dvl`），不在传感器 Config 内 |

#### 传感器一览

| 组件 | 说明 | 预设 |
|------|------|------|
| `FLS` | 前视声纳（FLS），射线投射检测地形+障碍物 | `terrain_profile` / `obstacle_avoidance` / `combined` |
| `DVL` | 多普勒速度计，water-track 速度 + 离底高度 | `no_noise` / `navigation` / `high_noise` / `velocity_only` |
| `USBL` | 超短基线声学定位，距离/方位/仰角 | `no_noise` / `low_noise` / `moderate_noise` / `high_noise` |

#### 归一化工具

| 函数 | 说明 |
|------|------|
| `normalize_vehicle_state()` | 载具状态归一化到 [-1, 1] |
| `normalize_heading_errors()` | 航向/俯仰误差归一化 |
| `normalize_current_velocity()` | 洋流速度归一化 |
| `normalize_energy_state()` | 能量状态归一化 |

#### DVL 传感器详细说明

DVL（Doppler Velocity Log）是 AUV 上最常见的导航传感器之一，提供两类测量：

| 测量 | 维度 | 归一化方式 | 说明 |
|------|------|-----------|------|
| velocity | 3 | `clip(v / 3.0, -1, 1)` | body-frame 相对水速度 (u, v, w) |
| altitude | 1 | `clip(alt / 60.0, 0, 1)` | 离底高度（需要 terrain，可选） |

**配置方式**：通过 `task_config` 中的 `enable_dvl: true/false` 控制开关，`dvl:` 段指定参数或预设。

```yaml
task_config:
  enable_dvl: true
  dvl:
    preset: navigation          # 或 no_noise / high_noise / velocity_only
    # velocity_noise_std: 0.02  # 可覆盖预设参数
    # include_altitude: true
```

**已集成的环境**：

| 环境 | DVL 默认预设 | 说明 |
|------|-------------|------|
| DepthTrackingEnv | `navigation` | velocity + altitude，辅助垂直通道控制 |
| TerrainFollowingEnv | `navigation` | velocity + altitude，补充 FLS 的离底高度感知 |
| TidalNavEnv | `velocity_only` | 仅 velocity，提供带噪声的自身运动信息 |
| WaypointNavEnv | `velocity_only` | 仅 velocity，提供带噪声的自身运动信息 |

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

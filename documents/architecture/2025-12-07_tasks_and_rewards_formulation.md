# Gym-Ocean 任务与奖励公式完整文档

**日期**: 2025-12-07
**版本**: 1.0
**作者**: Claude Code

---

## 目录

1. [概述](#概述)
2. [任务定义](#任务定义)
   - [路径跟踪 (Path Following)](#1-路径跟踪-path-following)
   - [悬停/定点保持 (Hover)](#2-悬停定点保持-hover)
   - [轨迹跟踪 (Trajectory Tracking)](#3-轨迹跟踪-trajectory-tracking)
   - [对接 (Docking)](#4-对接-docking)
   - [区域覆盖 (Area Coverage)](#5-区域覆盖-area-coverage)
3. [奖励组件](#奖励组件)
   - [跟踪奖励 (Tracking Rewards)](#跟踪奖励-tracking-rewards)
   - [能量奖励 (Energy Rewards)](#能量奖励-energy-rewards)
   - [平滑性奖励 (Smoothness Rewards)](#平滑性奖励-smoothness-rewards)
   - [避障奖励 (Obstacle Avoidance Rewards)](#避障奖励-obstacle-avoidance-rewards)
   - [安全性奖励 (Safety Rewards)](#安全性奖励-safety-rewards)
4. [约束成本 (Safe RL)](#约束成本-safe-rl)
5. [奖励组合策略](#奖励组合策略)

---

## 概述

Gym-Ocean 实现了模块化的任务-奖励系统：

```
Environment = PrimaryTask + RewardComponents + CostComponents
```

- **PrimaryTask**: 定义任务目标、成功/失败条件、进度跟踪
- **RewardComponent**: 可组合的奖励函数，支持多目标优化
- **CostComponent**: 约束成本，用于 Safe RL

### 坐标系统

- **NED (North-East-Down)**: 惯性坐标系
  - x: 北向 (North)
  - y: 东向 (East)
  - z: 深度 (Down, 负值表示水下)
- **Body Frame**: AUV 本体坐标系
  - u, v, w: 前进、横向、垂直速度
  - p, q, r: 滚转、俯仰、偏航角速度

### AUV 状态向量

12维状态: **η** = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]ᵀ

- 位置 (Position): **p** = [x, y, z]ᵀ ∈ ℝ³
- 姿态 (Attitude): **Θ** = [φ, θ, ψ]ᵀ ∈ ℝ³ (roll, pitch, yaw)
- 线速度 (Linear velocity): **v** = [u, v, w]ᵀ ∈ ℝ³
- 角速度 (Angular velocity): **ω** = [p, q, r]ᵀ ∈ ℝ³

---

## 任务定义

### 1. 路径跟踪 (Path Following)

**文件**: `gym_ocean/tasks/path_following/task.py`

#### 任务目标
跟随预定义的几何路径，到达终点。路径由一系列航点定义，不考虑时间参数。

#### 成功条件
```python
success = reached_goal  # 到达最终航点
```

#### 失败条件
```python
failure = collided OR seafloor_collision OR (|cross_track_error| > max_cte)
```

其中:
- `max_cross_track_error`: 最大横向偏差 (默认: 20.0m)

#### 进度计算
```
progress = min(distance_traveled / path_length, 1.0)
```

#### 关键状态变量
- `cross_track_error` (ε_cte): 横向偏差 (m)
- `heading_error` (ε_χ): 航向误差 (rad)
- `pitch_error` (ε_υ): 俯仰误差 (rad)
- `progress` (s): 路径参数 (m)

#### 数学定义

路径表示为参数化曲线: **p**_d(s), s ∈ [0, L]

**横向偏差 (Cross-Track Error)**:
```
ε_cte = ⟨(**p** - **p**_d), **n**⟩
```
其中 **n** 是路径法向量

**航向误差 (Heading Error)**:
```
ε_χ = ψ - ψ_d
ψ_d = atan2(dy_d/ds, dx_d/ds)
```

**俯仰误差 (Pitch Error)**:
```
ε_υ = θ - θ_d
θ_d = atan2(-dz_d/ds, √((dx_d/ds)² + (dy_d/ds)²))
```

#### 配置参数
```yaml
task:
  name: path_following
  max_cross_track_error: 20.0  # 最大横向偏差 (m)
```

---

### 2. 悬停/定点保持 (Hover)

**文件**: `gym_ocean/tasks/hover/task.py`

#### 任务目标
在目标位置保持定点，要求在容差范围内停留指定时间。

#### 成功条件
```python
success = (consecutive_stable_steps >= hold_duration)
```

其中稳定性判断:
```python
stable = ‖**p** - **p**_target‖ ≤ position_tolerance
```

#### 失败条件
```python
failure = collided OR seafloor_collision OR (position_error > max_position_error)
```

其中:
- `position_tolerance`: 位置容差 (默认: 1.0m)
- `hold_duration`: 保持时长 (默认: 100 steps)
- `max_position_error`: 最大位置误差 (默认: 20.0m)

#### 进度计算
```
progress = min(consecutive_stable_steps / hold_duration, 1.0)
```

#### 数学定义

**位置误差**:
```
ε_pos = ‖**p** - **p**_target‖₂ = √((x - x_t)² + (y - y_t)² + (z - z_t)²)
```

**速度惩罚**:
```
ε_vel = ‖**v**‖₂ = √(u² + v² + w²)
```
悬停时应该保持低速度

**稳定性进度**:
```
stability_progress = {
    consecutive_stable_steps / hold_duration,  if ε_pos ≤ tolerance
    0,                                          otherwise
}
```

#### 配置参数
```yaml
task:
  name: hover
  position_tolerance: 1.0      # 位置容差 (m)
  hold_duration: 100           # 保持时长 (steps)
  max_position_error: 20.0     # 最大位置误差 (m)
```

---

### 3. 轨迹跟踪 (Trajectory Tracking)

**文件**: `gym_ocean/tasks/trajectory_tracking/task.py`

#### 任务目标
跟随时间参数化的轨迹，既要跟踪位置，也要跟踪时间。

#### 成功条件
```python
success = trajectory_complete  # 在时间内完成轨迹
```

#### 失败条件
```python
failure = collided OR (position_error > max_position_error)
```

其中:
- `max_position_error`: 最大位置误差 (默认: 10.0m)

#### 进度计算
```
progress = min(time_progress / trajectory_duration, 1.0)
```

#### 数学定义

轨迹表示为时间参数化函数: **p**_d(t), t ∈ [0, T]

**位置误差**:
```
ε_pos(t) = ‖**p**(t) - **p**_d(t)‖₂
```

**速度误差**:
```
ε_vel(t) = ‖**v**(t) - **v**_d(t)‖₂
```

**时间进度**:
```
time_progress = t_current
```

#### 配置参数
```yaml
task:
  name: trajectory_tracking
  max_position_error: 10.0     # 最大位置误差 (m)
  trajectory_duration: 100.0   # 轨迹持续时间 (s)
```

---

### 4. 对接 (Docking)

**文件**: `gym_ocean/tasks/docking/task.py`

#### 任务目标
接近并对接到目标站点，要求正确的距离和姿态对齐。

#### 成功条件
```python
success = (docking_distance ≤ threshold) AND (alignment_error ≤ alignment_threshold)
```

#### 失败条件
```python
failure = collided OR (docking_distance > max_distance)
```

其中:
- `docking_distance`: 对接距离阈值 (默认: 1.0m)
- `alignment_threshold`: 姿态对齐阈值 (默认: 10°)
- `max_distance`: 最大允许距离 (默认: 50.0m)

#### 进度计算
```
progress = max(0, 1 - docking_distance / max_distance)
```

#### 数学定义

**对接距离**:
```
d_dock = ‖**p** - **p**_dock‖₂
```

**姿态对齐误差** (假设对接朝向为 ψ_dock):
```
ε_align = |ψ - ψ_dock|
```
需要 ε_align ≤ alignment_threshold

#### 配置参数
```yaml
task:
  name: docking
  docking_distance: 1.0           # 对接距离阈值 (m)
  alignment_threshold: 0.174533   # 姿态对齐阈值 (rad, 10°)
  max_distance: 50.0              # 最大允许距离 (m)
```

---

### 5. 区域覆盖 (Area Coverage)

**文件**: `gym_ocean/tasks/area_coverage/task.py`

#### 任务目标
使用 AUV 传感器完成指定区域的覆盖扫描，最大化覆盖率并最小化重复访问。

#### 成功条件
```python
success = (coverage_rate ≥ target_coverage)
```

#### 失败条件
```python
failure = collided OR seafloor_collision OR bounds_violation OR energy_depleted
```

其中:
- `target_coverage`: 目标覆盖率 (默认: 0.95)
- `max_bounds_violation`: 最大边界违反距离 (默认: 20.0m)
- `energy_budget`: 能量预算 (可选)

#### 进度计算
```
progress = coverage_rate = covered_cells / total_free_cells
```

#### 数学定义

**区域离散化**:
区域 A = [x_min, x_max] × [y_min, y_max] 被离散化为网格:
```
Grid: G = {g_ij | i = 0..N_x-1, j = 0..N_y-1}
Cell size: Δ = resolution
```

**传感器覆盖模型**:
```
Cell g_ij is covered if: ‖**p**_ij - **p**_auv‖₂ ≤ r_sensor
```
其中 r_sensor 是传感器半径

**覆盖率**:
```
coverage_rate = |Covered(G)| / |Free(G)|
```
其中:
- Covered(G): 已覆盖的网格单元集合
- Free(G): 可访问的网格单元集合 (排除障碍物)

**重复访问率**:
```
revisit_ratio = (total_visits - |Covered(G)|) / |Covered(G)|
```

**效率指标**:
```
efficiency = coverage_rate / (total_distance / area_size)
```

**边界违反**:
```
d_violation = max(0, x_min - x, x - x_max, y_min - y, y - y_max)
violation = (d_violation > max_bounds_violation)
```

**能量约束** (可选):
```
E_remaining = E_initial - ∫₀ᵗ (E_step + E_distance · ‖**v**‖) dt
energy_depleted = (E_remaining ≤ 0)
```

#### 配置参数
```yaml
task:
  name: area_coverage
  bounds: [0.0, 100.0, 0.0, 100.0]  # [x_min, x_max, y_min, y_max]
  resolution: 5.0                    # 网格分辨率 (m)
  sensor_radius: 10.0                # 传感器半径 (m)
  target_coverage: 0.95              # 目标覆盖率
  max_bounds_violation: 20.0         # 最大边界违反 (m)

  # 能量约束 (可选)
  use_energy_constraint: false
  initial_energy: 1000.0             # 初始能量
  energy_cost_per_step: 1.0          # 每步能量消耗
  energy_cost_per_meter: 0.5         # 每米能量消耗

  # 覆盖里程碑 (用于奖励)
  coverage_milestones: [0.25, 0.50, 0.75, 0.90, 0.95]
```

---

## 奖励组件

### 跟踪奖励 (Tracking Rewards)

**文件**: `gym_ocean/envs/rewards/tracking.py`

#### 1. TrackingReward (路径跟踪奖励)

**适用任务**: Path Following

**公式**:
```
r_tracking = -w_cte · (ε̃_cte)² - w_χ · (ε̃_χ)² - w_υ · (ε̃_υ)² + w_prog · Δs
```

其中:
- **横向偏差惩罚**:
  ```
  ε̃_cte = min(|ε_cte| / ε_cte_max, 1.0)
  penalty_cte = w_cte · (ε̃_cte)²
  ```

- **航向误差惩罚**:
  ```
  ε̃_χ = min(|ε_χ| / π, 1.0)
  penalty_χ = w_χ · (ε̃_χ)²
  ```

- **俯仰误差惩罚**:
  ```
  ε̃_υ = min(|ε_υ| / (π/2), 1.0)
  penalty_υ = w_υ · (ε̃_υ)²
  ```

- **进度奖励**:
  ```
  Δs = s(t) - s(t-1)  # 路径进度增量
  reward_prog = w_prog · max(Δs, 0)
  ```

**配置参数**:
```yaml
tracking:
  use_cross_track_error: true      # 是否使用横向偏差
  max_cross_track_error: 20.0      # 最大横向偏差归一化
  cross_track_weight: 1.0          # 横向偏差权重
  heading_weight: 0.5              # 航向误差权重
  pitch_weight: 0.3                # 俯仰误差权重
  progress_weight: 0.5             # 进度奖励权重
```

**gym_auv 兼容模式**:
```yaml
tracking:
  use_cross_track_error: false     # gym_auv 不使用横向偏差
  use_normalized_errors: true      # 使用预归一化的误差 (chi_error, upsilon_error)
```

#### 2. PositionTrackingReward (位置跟踪奖励)

**适用任务**: Hover, Trajectory Tracking

**公式**:
```
r_pos = -(ε̃_pos)² - w_vel · (ε̃_vel)²
```

其中:
- **位置误差惩罚**:
  ```
  ε_pos = ‖**p** - **p**_target‖₂
  ε̃_pos = min(ε_pos / ε_pos_max, 1.0)
  penalty_pos = (ε̃_pos)²
  ```

- **速度惩罚** (悬停时应该低速):
  ```
  ε_vel = ‖**v**‖₂ = √(u² + v² + w²)
  ε̃_vel = min(ε_vel / v_max, 1.0)
  penalty_vel = w_vel · (ε̃_vel)²
  ```

**配置参数**:
```yaml
position_tracking:
  max_position_error: 20.0     # 位置误差归一化 (m)
  velocity_weight: 0.3         # 速度惩罚权重
  max_velocity: 3.0            # 最大速度归一化 (m/s)
```

#### 3. TrajectoryTrackingReward (轨迹跟踪奖励)

**适用任务**: Trajectory Tracking

**公式**:
```
r_traj = -w_pos · (ε̃_pos)² - w_vel · (ε̃_vel)²
```

其中:
- **位置误差惩罚**:
  ```
  ε_pos = ‖**p**(t) - **p**_d(t)‖₂
  ε̃_pos = min(ε_pos / ε_pos_max, 1.0)
  ```

- **速度误差惩罚**:
  ```
  ε_vel = ‖**v**(t) - **v**_d(t)‖₂
  ε̃_vel = min(ε_vel / ε_vel_max, 1.0)
  ```

**配置参数**:
```yaml
trajectory_tracking:
  max_position_error: 10.0     # 位置误差归一化 (m)
  max_velocity_error: 2.0      # 速度误差归一化 (m/s)
  position_weight: 1.0         # 位置权重
  velocity_weight: 0.5         # 速度权重
```

---

### 能量奖励 (Energy Rewards)

**文件**: `gym_ocean/envs/rewards/energy.py`

#### 1. EnergyReward (能量效率奖励)

**适用任务**: 所有任务

基于 gym_auv 的能量奖励，结合功率惩罚和效率奖励。

**公式**:
```
r_energy = r_efficiency - penalty_power
```

其中:

**功率惩罚** (gym_auv 风格):
```
P = current power consumption (W)
penalty_power = (P / 100)² · coeff_penalty
```

**效率奖励**:
```
efficiency = (progress / path_length) / (E_total / 1000)
r_efficiency = efficiency · coeff_efficiency
r_efficiency = min(r_efficiency, r_efficiency_max)  # 防止早期值过大
```

**配置参数**:
```yaml
energy:
  penalty_coefficient: 0.1          # 功率惩罚系数
  efficiency_coefficient: 0.05      # 效率奖励系数 (降低以平衡)
  max_efficiency_reward: 0.05       # 最大效率奖励
  power_normalization: 100.0        # 功率归一化 (gym_auv: 100)
  energy_normalization: 1000.0      # 能量归一化 (gym_auv: 1000)
```

**数学细节**:

AUV 功率消耗模型:
```
P(t) = τᵀ · **v**(t)
```
其中 τ 是推力向量

累积能量:
```
E_total = ∫₀ᵗ P(τ) dτ
```

#### 2. EnergyEfficiencyReward (能量效率奖励)

**公式**:
```
r_eff = {
    (E_expected - E_actual) / E_expected,  if Δs > 0 and E_actual < E_expected
    -0.5 · (E_actual - E_expected) / E_expected,  if Δs > 0 and E_actual > E_expected
    -0.01 · E_step / E_per_meter,  if Δs = 0
}
```

其中:
```
E_expected = Δs · energy_per_meter
```

---

### 平滑性奖励 (Smoothness Rewards)

**文件**: `gym_ocean/envs/rewards/smoothness.py`

#### 1. SmoothnessReward (控制平滑性)

**适用任务**: 所有任务

**公式**:
```
r_smooth = -w_mag · ‖**a**‖² - w_change · ‖Δ**a**‖²
```

其中:
- **动作幅度惩罚**:
  ```
  ‖**a**‖̃ = ‖**a**‖₂ / (n · scale)
  penalty_mag = w_mag · (‖**a**‖̃)²
  ```

- **动作变化惩罚**:
  ```
  Δ**a** = **a**(t) - **a**(t-1)
  ‖Δ**a**‖̃ = ‖Δ**a**‖₂ / (2 · scale · n)
  penalty_change = w_change · (‖Δ**a**‖̃)²
  ```

**配置参数**:
```yaml
smoothness:
  action_magnitude_weight: 0.3     # 动作幅度权重
  action_change_weight: 0.7        # 动作变化权重
  action_scale: 1.0                # 动作归一化尺度
```

#### 2. RollStabilityReward (滚转稳定性)

**适用任务**: 所有任务 (特别是 gym_auv 兼容)

**公式** (gym_auv 风格):
```
r_roll = φ² · w_roll + ṗ² · w_rollrate
```

其中:
- φ: 滚转角 (roll, rad)
- ṗ: 滚转角速度 (roll rate, rad/s)
- w_roll, w_rollrate: 权重 (默认: -1.0, 表示惩罚)

**配置参数**:
```yaml
roll_stability:
  roll_weight: -1.0         # 滚转角惩罚权重
  rollrate_weight: -1.0     # 滚转角速度惩罚权重
```

#### 3. RudderUsageReward & ElevatorUsageReward

**公式** (gym_auv 风格):
```
r_rudder = -δ_r²    # δ_r: 舵角
r_elevator = -δ_e²  # δ_e: 升降舵角
```

支持 2D 动作 `[δ_r, δ_e]` 和 3D 动作 `[τ, δ_r, δ_e]`

**配置参数**:
```yaml
rudder_usage:
  default_weight: 0.1      # 外部权重 (正值)
  action_dim: auto         # 'auto', 2, or 3

elevator_usage:
  default_weight: 0.1
  action_dim: auto
```

#### 4. AngularVelocityReward (角速度惩罚)

**公式**:
```
r_ω = -(‖**ω**‖̃)²
```

其中:
```
‖**ω**‖̃ = min(‖**ω**‖₂ / ω_max, 1.0)
**ω** = [p, q, r]ᵀ
```

**配置参数**:
```yaml
angular_velocity:
  max_angular_velocity: 1.0     # 最大角速度 (rad/s)
```

---

### 避障奖励 (Obstacle Avoidance Rewards)

**文件**: `gym_ocean/envs/rewards/obstacle_avoidance.py`

#### 1. ObstacleAvoidanceReward

**适用任务**: 所有任务

支持两种模式:

##### 模式 A: 距离模式 (Distance-based)

**公式**:
```
r_obst = {
    0,                                    if d ≥ d_safe
    -penalty_profile(d),                  if d_crit < d < d_safe
    -P_max,                               if d ≤ d_crit
    -P_collision,                         if collided
}
```

其中:

**安全区惩罚**:
```
ratio = (d_safe - d) / (d_safe - d_crit)
penalty_quadratic = P_max · 0.5 · ratio²
penalty_exponential = P_max · 0.5 · (e^ratio - 1) / (e - 1)
```

**临界区惩罚**:
```
ratio = (d_crit - d) / (d_crit - d_coll)
penalty_critical = P_max · (0.5 + 0.5 · ratio)
```

**配置参数**:
```yaml
obstacle_avoidance:
  mode: distance                    # 'distance' or 'sensor'
  safety_distance: 5.0              # 开始惩罚距离 (m)
  critical_distance: 2.0            # 高惩罚距离 (m)
  collision_distance: 1.0           # 碰撞距离 (m)
  penalty_profile: quadratic        # 'linear', 'quadratic', 'exponential'
  max_penalty: 10.0                 # 最大惩罚
  collision_penalty: 100.0          # 碰撞惩罚
```

##### 模式 B: 传感器模式 (Sensor-based, gym_auv)

**公式** (gym_auv penalize_obstacle_closeness):
```
r_colav = -∑ᵢ ∑ⱼ [ βᵢⱼ · (1 / (γ_c · max(1 - cᵢⱼ, ε_c)²))² ] / ∑ᵢⱼ βᵢⱼ
```

其中:
- cᵢⱼ: 传感器读数 (0-1, 1表示最近)
- βᵢⱼ: 方向权重 (前方障碍物权重更高)
  ```
  β_h = 1 - |θ_h| / θ_h_max
  β_v = 1 - |θ_v| / θ_v_max
  βᵢⱼ = β_h · β_v + ε
  ```
- γ_c = sonar_range / 2
- ε_c = 0.05 (防止除零)

**配置参数**:
```yaml
obstacle_avoidance:
  mode: sensor                      # 传感器模式
  sonar_range: 30.0                 # 声呐范围 (m)
  sensor_span: [120, 40]            # 传感器角度范围 [水平, 垂直] (度)
```

#### 2. SeafloorAvoidanceReward (海底避障)

**公式**:
```
r_seafloor = {
    0,                                    if h ≥ h_min
    -P_max · ratio,                       if h_crit < h < h_min
    -P_max,                               if h ≤ h_crit
    -2 · P_max,                           if seafloor_collision
}
```

其中:
- h: 海底间隙 (m)
- ratio = (h_min - h) / (h_min - h_crit)

**配置参数**:
```yaml
seafloor_avoidance:
  min_clearance: 3.0          # 最小间隙 (m)
  critical_clearance: 1.0     # 临界间隙 (m)
  max_penalty: 5.0            # 最大惩罚
```

---

### 安全性奖励 (Safety Rewards)

**文件**: `gym_ocean/envs/rewards/safety.py`

#### 1. SafetyReward (操作安全性)

**适用任务**: 所有任务

**公式**:
```
r_safety = r_vel + r_att + r_depth
```

其中:

**速度安全性**:
```
r_vel = {
    -w_vel · ((‖**v**‖ - v_max) / v_max)²,  if ‖**v**‖ > v_max
    0,                                       otherwise
} + {
    -w_vel · ((‖**ω**‖ - ω_max) / ω_max)²,  if ‖**ω**‖ > ω_max
    0,                                        otherwise
}
```

**姿态安全性**:
```
r_att = {
    -w_att · ((|φ| - φ_max) / φ_max)²,  if |φ| > φ_max
    0,                                    otherwise
} + {
    -w_att · ((|θ| - θ_max) / θ_max)²,  if |θ| > θ_max
    0,                                    otherwise
}
```

**深度安全性**:
```
r_depth = {
    -w_depth · ((z - z_min) / |z_min|)²,    if z > z_min (太浅)
    0,                                       if z_min ≤ z ≤ z_max
    -w_depth · ((z_max - z) / |z_max|)²,    if z < z_max (太深)
}
```

**配置参数**:
```yaml
safety:
  max_linear_velocity: 3.0         # 最大线速度 (m/s)
  max_angular_velocity: 1.0        # 最大角速度 (rad/s)
  max_roll: 0.5236                 # 最大滚转角 (rad, 30°)
  max_pitch: 0.7854                # 最大俯仰角 (rad, 45°)
  min_depth: -2.0                  # 最小深度 (m, 负值表示水下)
  max_depth: -100.0                # 最大深度 (m)
  velocity_weight: 0.3             # 速度权重
  attitude_weight: 0.3             # 姿态权重
  depth_weight: 0.4                # 深度权重
```

---

## 约束成本 (Safe RL)

Safe RL 使用约束成本函数 **c(s, a)** ≥ 0，通过 Lagrangian 方法或 CPO/PPO-Lagrangian 算法优化：

```
maximize  E[∑ r_t]
subject to  E[∑ c_t] ≤ d  (cost limit)
```

### 1. CollisionCost (碰撞约束)

**文件**: `gym_ocean/envs/rewards/obstacle_avoidance.py`

**公式**:
```
c_collision = {
    C_coll,                              if collided
    C_prox · (1 + 5 · ratio),            if d ≤ d_crit
    C_prox · ratio,                      if d_crit < d < d_safe
    0,                                    if d ≥ d_safe
}
```

其中:
```
ratio_critical = (d_crit - d) / d_crit
ratio_safety = (d_safe - d) / (d_safe - d_crit)
```

**配置参数**:
```yaml
collision_cost:
  cost_limit: 25.0              # 每episode成本限制
  safety_distance: 3.0          # 安全距离 (m)
  critical_distance: 1.5        # 临界距离 (m)
  proximity_cost: 1.0           # 接近成本
  collision_cost: 10.0          # 碰撞成本
```

### 2. VelocityCost (速度约束)

**文件**: `gym_ocean/envs/rewards/safety.py`

**公式**:
```
c_vel = {
    (‖**v**‖ - v_max) / v_max,  if ‖**v**‖ > v_max
    0,                           otherwise
} + {
    (‖**ω**‖ - ω_max) / ω_max,  if ‖**ω**‖ > ω_max
    0,                           otherwise
}
```

**配置参数**:
```yaml
velocity_cost:
  cost_limit: 10.0
  max_linear_velocity: 3.0      # m/s
  max_angular_velocity: 1.0     # rad/s
```

### 3. AttitudeCost (姿态约束)

**公式**:
```
c_att = {
    (|φ| - φ_max) / φ_max,  if |φ| > φ_max
    0,                       otherwise
} + {
    (|θ| - θ_max) / θ_max,  if |θ| > θ_max
    0,                       otherwise
}
```

**配置参数**:
```yaml
attitude_cost:
  cost_limit: 10.0
  max_roll: 0.5236          # rad (30°)
  max_pitch: 0.7854         # rad (45°)
```

### 4. EnergyCost (能量约束)

**文件**: `gym_ocean/envs/rewards/energy.py`

**公式**:
```
c_energy = {
    (P - P_threshold) / P_max,  if P > P_threshold
    0,                           otherwise
} + {
    (E_cumulative - E_budget) / E_budget,  if E_cumulative > E_budget
    0,                                      otherwise
}
```

**配置参数**:
```yaml
energy_cost:
  cost_limit: 50.0
  max_power: 200.0              # W
  power_threshold: 150.0        # W
  energy_budget: 50000.0        # J
```

### 5. DepthCost (深度约束)

**公式**:
```
c_depth = {
    (z - z_min) / |z_min|,      if z > z_min
    0,                           if z_min ≤ z ≤ z_max
    (z_max - z) / |z_max|,      if z < z_max
}
```

**配置参数**:
```yaml
depth_cost:
  cost_limit: 5.0
  min_depth: -2.0           # m
  max_depth: -100.0         # m
```

---

## 奖励组合策略

### 总奖励函数

```
r_total = ∑ᵢ wᵢ · rᵢ(s, a, s')
```

其中:
- rᵢ: 第 i 个奖励组件
- wᵢ: 对应权重

### 典型组合示例

#### 1. 路径跟踪 (Path Following)

```yaml
rewards:
  - tracking
  - obstacle_avoidance
  - energy
  - smoothness

reward_weights:
  tracking: 1.0
  obstacle_avoidance: 0.5
  energy: 0.1
  smoothness: 0.1
```

**总奖励**:
```
r = 1.0 · r_tracking + 0.5 · r_obst + 0.1 · r_energy + 0.1 · r_smooth
```

#### 2. 悬停 (Hover)

```yaml
rewards:
  - position_tracking
  - smoothness
  - angular_velocity

reward_weights:
  position_tracking: 1.0
  smoothness: 0.2
  angular_velocity: 0.15
```

**总奖励**:
```
r = 1.0 · r_pos + 0.2 · r_smooth + 0.15 · r_ω
```

#### 3. 区域覆盖 (Area Coverage)

```yaml
rewards:
  - coverage_progress       # 覆盖进度奖励
  - coverage_efficiency     # 覆盖效率奖励
  - obstacle_avoidance
  - energy_efficiency

reward_weights:
  coverage_progress: 1.0
  coverage_efficiency: 0.5
  obstacle_avoidance: 0.3
  energy_efficiency: 0.2
```

#### 4. Safe RL 配置

```yaml
# 奖励组件
rewards:
  - tracking
  - energy

reward_weights:
  tracking: 1.0
  energy: 0.1

# 约束成本
costs:
  - collision
  - velocity
  - attitude

cost_weights:
  collision: 1.0
  velocity: 0.5
  attitude: 0.3

# Safe RL 参数
cost_limit: 25.0      # 每episode总成本限制
```

**Safe RL 优化目标**:
```
maximize  E[∑ᵗ γᵗ r_t]
subject to  E[∑ᵗ γᵗ c_t] ≤ d
```

其中:
```
c_t = ∑ᵢ wᵢᶜ · cᵢ(s_t, a_t, s_{t+1})
```

### gym_auv 兼容配置

```yaml
# gym_auv 风格的路径跟踪
rewards:
  - tracking
  - energy
  - roll_stability
  - rudder_usage
  - elevator_usage

reward_weights:
  tracking: 1.0
  energy: 1.0
  roll_stability: 1.0
  rudder_usage: 0.1
  elevator_usage: 0.1

# 跟踪奖励配置 (gym_auv 风格)
tracking:
  use_cross_track_error: false      # gym_auv 不使用横向偏差
  use_normalized_errors: true       # 使用预归一化误差
  heading_weight: 1.0
  pitch_weight: 1.0

# 能量奖励配置 (gym_auv 风格)
energy:
  penalty_coefficient: 0.1          # gym_auv: energy_penalty_coeff
  efficiency_coefficient: 0.05      # 降低以平衡
  power_normalization: 100.0
  energy_normalization: 1000.0

# 滚转稳定性 (gym_auv 风格)
roll_stability:
  roll_weight: -1.0                 # gym_auv: reward_roll
  rollrate_weight: -1.0             # gym_auv: reward_rollrate
```

---

## 使用示例

### 1. 创建带奖励组合的环境

```python
from gym_ocean import AUVEnv

# 路径跟踪任务
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'obstacle_avoidance', 'energy', 'smoothness'],
    reward_weights={
        'tracking': 1.0,
        'obstacle_avoidance': 0.5,
        'energy': 0.1,
        'smoothness': 0.1
    }
)

# 悬停任务
env = AUVEnv(
    task='hover',
    rewards=['position_tracking', 'smoothness'],
    reward_weights={
        'position_tracking': 1.0,
        'smoothness': 0.2
    }
)
```

### 2. Safe RL 环境

```python
from gym_ocean import AUVEnv, wrap_safe_rl

# 创建带约束的环境
env = AUVEnv(
    task='path_following',
    rewards=['tracking', 'energy'],
    reward_weights={'tracking': 1.0, 'energy': 0.1},
    costs=['collision', 'velocity'],
    cost_weights={'collision': 1.0, 'velocity': 0.5}
)

# 包装为 Safe RL 环境
safe_env = wrap_safe_rl(env)

# Step 返回 cost
obs, reward, terminated, truncated, info = safe_env.step(action)
cost = info['cost']  # 总成本
```

### 3. 从配置文件加载

```python
from gym_ocean import create_env_from_config

# 加载预定义配置
env = create_env_from_config('path_following/benchmarks/energy_efficiency')
env = create_env_from_config('hover/benchmarks/hover_stability')
```

---

## 附录：符号表

| 符号 | 含义 | 单位 |
|------|------|------|
| **p** = [x, y, z]ᵀ | 位置向量 (NED) | m |
| **Θ** = [φ, θ, ψ]ᵀ | 姿态角 (roll, pitch, yaw) | rad |
| **v** = [u, v, w]ᵀ | 线速度 (body frame) | m/s |
| **ω** = [p, q, r]ᵀ | 角速度 (body frame) | rad/s |
| **a** | 动作向量 | - |
| ε_cte | 横向偏差 (cross-track error) | m |
| ε_χ | 航向误差 (heading error) | rad |
| ε_υ | 俯仰误差 (pitch error) | rad |
| ε_pos | 位置误差 | m |
| s | 路径参数 | m |
| P | 功率 | W |
| E | 能量 | J |
| d | 障碍物距离 | m |
| h | 海底间隙 | m |
| φ, θ, ψ | 滚转、俯仰、偏航角 | rad |
| τ | 推力/力矩向量 | N, N·m |
| w, wᵢ | 权重系数 | - |
| γ | 折扣因子 | - |


---

## 可视化系统

可视化系统已重构为模块化架构，详细文档请参见:

**[可视化系统架构文档](./2025-12-08_visualization_architecture.md)**

### 快速概览

所有 5 种任务均已实现完整的可视化支持:

| 任务 | 状态 | 主要功能 |
|------|------|----------|
| Path Following | ✅ | 3D路径、航点、横向偏差指示 |
| Hover | ✅ | 目标点、容差球、稳定进度 |
| Trajectory Tracking | ✅ | 时间轨迹、移动目标、速度矢量 |
| Docking | ✅ | 对接站、对齐扇形、阶段指示 |
| Area Coverage | ✅ | 覆盖热图、传感器足迹、进度条 |

### 基础用法

```python
from gym_ocean.visualization import get_task_visualizer, list_task_visualizers

# 查看可用可视化器
print(list_task_visualizers())
# ['path_following', 'hover', 'trajectory_tracking', 'docking', 'area_coverage']

# 获取任务可视化器
viz = get_task_visualizer('area_coverage')

# 绘制
viz.draw_3d(ax3d, env)
viz.draw_top_view(ax2d, env)
viz.draw_info_panel(ax_info, env)
```

---

## 参考文献

1. Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*. Wiley.
2. Breivik, M., & Fossen, T. I. (2008). Guidance laws for autonomous underwater vehicles. *Modeling, Identification and Control*.
3. gym_auv: https://github.com/haakonrob/gym-auv
4. Safe Reinforcement Learning: Achiam et al. (2017), "Constrained Policy Optimization"

---

**文档版本**: 1.2
**最后更新**: 2025-12-08
**维护者**: Gym-Ocean Team

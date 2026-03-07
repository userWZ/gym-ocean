---
title: 轨迹跟踪模块
version: 2.1.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 轨迹跟踪模块 (Trajectory Tracking)

轨迹跟踪要求 AUV 不仅在空间上对齐参考曲线，还要在时间上同步。

## 1. 架构概览

```
generation/trajectory_generator.py
├── Trajectory          # 时间参数化轨迹数据类 p_d(t)
├── TrajectoryConfig    # 轨迹生成配置
└── generate_trajectory # 根据配置生成 Trajectory 对象

navigation/trajectory_tracker.py
└── TrajectoryTracker   # LOS 制导（对标 PathFollower）
```

**设计原则**：
- `Trajectory`（轨迹是什么）在 `generation/`
- `TrajectoryTracker`（怎么跟轨迹）在 `navigation/`
- TrajectoryTracker 使用与 PathFollower **完全相同**的 LOS 制导律

## 2. Trajectory 类

`Trajectory` 由三个解析函数直接定义，无离散航点中间表示：

```python
traj = Trajectory(
    pos_fn=lambda t: np.array([t, np.sin(t), -10]),
    vel_fn=lambda t: np.array([1, np.cos(t), 0]),
    acc_fn=lambda t: np.array([0, -np.sin(t), 0]),
    duration=60.0,
)

traj.position(t)    # → [x, y, z]
traj.velocity(t)    # → [vx, vy, vz]（世界系）
traj.acceleration(t)
traj.attitude(t)    # → [roll, pitch, yaw]（从速度推导）
traj.get_direction_angles(t)  # → (azimuth, elevation)
traj.is_complete(t) # → bool
traj.length         # 弧长（数值积分，带缓存）
traj.sample(n)      # 均匀采样 n 个点
```

### 支持的轨迹类型

| 类型 | 说明 |
|------|------|
| `helix` | 螺旋下潜/上升 |
| `figure8` | 水平 8 字形 (Lissajous) |
| `lawnmower` | 锯齿形覆盖 |
| `sinusoidal` | 正弦蛇形 |
| `straight` | 等速直线（baseline） |

## 3. TrajectoryTracker（LOS 制导）

**TrajectoryTracker 不是控制器**——它只计算误差和制导信号，所有控制决策由 DRL agent 做出。

### 3.1 核心算法

与 PathFollower 完全相同的 LOS 制导律，区别仅在于参考源：

1. **路径坐标系分解**：将 `vehicle_pos - trajectory.position(t)` 投影到 Serret-Frenet 路径坐标系

```python
R_path = Rz(traj_heading) @ Ry(traj_pitch)
error_path = R_path.T @ (vehicle_pos - traj_pos)
cross_track_error = error_path[1]
altitude_error    = error_path[2]
```

2. **LOS 制导**：

$$\chi_d = \chi_{traj} + \arctan\left(\frac{-e_{ct}}{\Delta}\right)$$

$$\upsilon_d = \upsilon_{traj} + \arctan\left(\frac{h}{\sqrt{e_{ct}^2 + \Delta^2}}\right)$$

3. **误差输出**：

```python
heading_error = ssa(vehicle_yaw - desired_heading)   # 相对 LOS 方向
pitch_error   = ssa(vehicle_pitch - desired_pitch)    # 相对 LOS 方向
```

`heading_error` / `pitch_error` 是相对于 **LOS 修正方向**，不是轨迹切线方向——给 DRL agent 提供"应该往哪转才能回到轨迹上"的直接信号。

### 3.2 额外输出

- `position_error`: 3D 世界系位置误差向量
- `velocity_error`: 3D 世界系速度误差向量
- `speed_error`: 巡航速度误差（标量，归一化）

### 3.3 与 TT_OA 的对比

`TrajectoryTracker` 的 LOS 制导与另一个轨迹跟踪实现 TT_OA 的 `_update_desired_states` 在数学上完全等价：

| 步骤 | TT_OA | TrajectoryTracker |
|------|-------|-------------------|
| 切线方向 | `arctan2(y_d, x_d)` | `trajectory.get_direction_angles(t)` |
| 旋转矩阵 | `(Rz(α) @ Ry(β)).T` | `Rzyx(0, pitch, heading).T` |
| 航向 LOS | `α + arctan(-ye/δ₁)` | `heading + arctan2(-e_ct, Δ)` |
| 俯仰 LOS | `β + arctan(ze/δ₂)` | `pitch + arctan2(h, √(e²+Δ²))` |

## 4. TrajectoryTrackingEnv v2

### 4.1 工作流程

```python
# __init__: 创建 TrajectoryTracker
self.tracker = TrajectoryTracker(
    lookahead_distance=tc.lookahead_distance,
    cruise_speed=tc.cruise_speed,
)

# _task_reset(): 生成轨迹
self.trajectory = generate_trajectory(config, terrain)

# _task_step(): 每步更新 LOS 误差
vel_world = R @ self.vehicle.relative_velocity[:3]
self.tracker.update(
    t=self.current_time,
    vehicle_position=self.vehicle.position,
    vehicle_velocity_world=vel_world,
    vehicle_attitude=self.vehicle.attitude,
    trajectory=self.trajectory,
)

# _get_observation(): 直接使用 tracker 的误差
obs = [..., tracker.heading_error, tracker.pitch_error, ...]
```

### 4.2 观测空间 (~48 维)

| 部分 | 维度 | 说明 |
|------|------|------|
| 载具状态 | 9 | 线速度 + 姿态 + 角速度 |
| 洋流速度 | 3 | (若启用) |
| 位置误差 | 3 | `position_error / 20.0`，裁剪至 [-1, 1] |
| 速度误差 | 3 | `velocity_error / 5.0`，裁剪至 [-1, 1] |
| 航向/俯仰误差 | 2 | LOS 制导后的误差 |
| 时间进度 | 1 | `t / T` |
| 前方曲率 | 2 | 近/远处航向变化量 |
| 终点距离 | 1 | 归一化距离 |
| FLS 距离 | 24 | ForwardLookingSonar 归一化距离读数 |

### 4.3 奖励组件

| 组件 | 说明 |
|------|------|
| `tracking` | `-k_pos · tanh(pos_err/scale) - k_vel · tanh(vel_err/scale) + k_head · (cos(heading_err) - 1)` |
| `time_progress` | `k · max(Δ(t/T), 0)` — 鼓励时间推进 |
| `attitude` | `-k_roll · roll² - k_stability · pitch²` |
| `completion` | 轨迹完成奖励 |
| `collision` | 碰撞惩罚 |

### 4.4 终止条件

- **成功**：`trajectory.is_complete(t)`
- **失败**：
  - 位置误差 `‖pos_error‖ > max_position_error`
  - 航向偏离 `|heading_error| > 0.75π`（前 200 步豁免）
  - 通用截断（碰撞、步数超限、姿态异常）

## 5. 避障与轨迹跟踪

TrajectoryTrackingEnv 集成了 `ForwardLookingSonar`（obstacle_avoidance 预设，24 波束），为 DRL agent 提供障碍物距离感知。

当前设计中：
- FLS 射线投射检测球、胶囊、圆柱等几何障碍物（解析求交）
- 碰撞检测仍由 `BaseAUVEnv` 的 `CollisionDetector` 负责
- DRL agent 利用 FLS 观测自行学习在跟踪精度和避障之间平衡
- 默认配置无障碍物（`obstacles.count = 0`）

对于需要动态轨迹重规划的场景，建议使用 Path Following + 局部避障。

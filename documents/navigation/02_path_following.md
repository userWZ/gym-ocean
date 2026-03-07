---
title: 路径跟随模块
version: 2.1.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 路径跟随模块 (Path Following)

Path Following 是 Gym-Ocean 中路径跟踪和地形跟随任务的核心机制。

## 1. 问题定义

### 1.1 目标
给定一条弧长参数化路径 $\mathbf{p}(u)$（由 QPMI 从航点生成），控制 AUV 收敛到该路径并沿其运动。
* **不考虑时间**：只关心几何收敛。
* **关注横向误差**：最小化 cross-track 和 altitude 偏差。

### 1.2 误差定义（Serret-Frenet 路径坐标系）

将世界系位置误差 `error = vehicle_pos - path_pos(u)` 投影到路径切线坐标系：

```python
R_path = Rz(path_heading) @ Ry(path_pitch)
error_path = R_path.T @ (vehicle_pos - path_pos)
cross_track_error = error_path[1]   # 横向误差
altitude_error    = error_path[2]   # 高度误差
```

## 2. 导航组件

### 2.1 PathFollower（底层 LOS 制导）

`PathFollower` 实现 LOS 制导律，将位置误差转换为期望姿态角。

**LOS 制导律**：

$$\chi_d = \chi_p + \arctan\left(\frac{-e_{ct}}{\Delta}\right)$$

$$\upsilon_d = \upsilon_p + \arctan\left(\frac{h}{\sqrt{e_{ct}^2 + \Delta^2}}\right)$$

其中 $\Delta$ 为前视距离 (lookahead_distance)。

**输出**：
- `heading_error = ssa(vehicle_yaw - desired_heading)` — 相对于 LOS 方向
- `pitch_error = ssa(vehicle_pitch - desired_pitch)` — 相对于 LOS 方向
- `cross_track_error`, `altitude_error`, `speed_error`

### 2.2 PathProgressTracker（统一进度追踪）

`PathProgressTracker` 是 **PathFollowingEnv 和 TerrainFollowingEnv 实际使用的组件**，它合并了原 PathFollower + WaypointManager 的全部职责：

**核心设计**：
- `progress`（弧长参数）作为唯一核心状态，单调递增
- 航点通过、跟踪误差、制导指令全部由 progress 派生
- 搜索范围基于物理约束（上一步 progress ± margin），防止 S 形路径跳段

```python
class PathProgressTracker:
    def update(self, vehicle_position, vehicle_velocity, vehicle_attitude) -> Dict:
        # 1. 在 [prev_progress, prev_progress + margin] 区间搜索最近点
        # 2. progress 单调递增更新
        # 3. 由 progress 派生航点通过判定
        # 4. Serret-Frenet 误差分解 + LOS 制导
        # 返回完整误差字典
```

**为什么替代 PathFollower + WaypointManager？**

旧架构中 WaypointManager 基于欧氏距离判定航点通过，在 S 形路径中 AUV 可能切弯而跳过航点；PathFollower 依赖外部提供的 progress，三者间存在循环依赖。PathProgressTracker 用单一单调 progress 状态消除了这些问题。

**属性**（对环境层透明可用）：
- `progress`, `cross_track_error`, `altitude_error`
- `heading_error`, `pitch_error`, `speed_error`
- `waypoint_index`, `waypoint_just_passed`, `n_waypoints`
- `reached_goal`

## 3. 速度控制

PathFollower / PathProgressTracker 集成了可选的定速巡航：

| 模式 | 行为 | 适用场景 |
|------|------|----------|
| `enable_speed_control=True` | `speed_error = clip((cruise - u) / 2, -1, 1)` | 需要稳定巡航速度 |
| `enable_speed_control=False` | 不计算速度误差 | 速度由 RL Agent 自由控制 |

## 4. 在任务环境中的使用

### PathFollowingEnv v2

```python
# _task_reset()
self.tracker = PathProgressTracker(
    path=self.path,
    waypoint_us=path.us,
    lookahead_distance=self._lookahead_distance,
    cruise_speed=self._cruise_speed,
)

# _task_step()
self.tracker.update(
    vehicle_position=self.vehicle.position,
    vehicle_velocity=self.vehicle.relative_velocity[:3],
    vehicle_attitude=self.vehicle.attitude,
)

# _get_observation() — 直接使用 tracker 的 LOS 误差
obs = [..., tracker.heading_error, tracker.pitch_error]

# _compute_reward() — 使用 tracker 的跟踪状态
state_dict['cross_track_error'] = tracker.cross_track_error
state_dict['waypoint_just_passed'] = tracker.waypoint_just_passed
```

### TerrainFollowingEnv v2

与 PathFollowingEnv 相同的 PathProgressTracker 用法，额外增加 FLS 地形感知和间隙观测。

## 5. 障碍物感知（ForwardLookingSonar）

PathFollowingEnv 和 TerrainFollowingEnv 均集成了 `ForwardLookingSonar`（FLS），将障碍物/地形距离读数作为观测的一部分。

- **PathFollowingEnv**: 使用 `FLSConfig.obstacle_avoidance()` 预设（24 波束），检测球、胶囊、圆柱障碍物
- **TerrainFollowingEnv**: 使用 `FLSConfig.terrain_profile()` 预设（18 波束），通过射线步进检测前方地形 + 障碍物

FLS 由各子环境在 `__init__` 中创建，在 `_task_reset` 中重置，在 `_on_reset_complete` 和 `_task_step` 中扫描，输出归一化距离用于观测构建。

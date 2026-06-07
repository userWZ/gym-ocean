---
title: 路径进度管理
version: 2.0.0
created: 2025-12-17
updated: 2026-03-04
status: published
---

# 路径进度管理

> **重要**：原 `WaypointManager` 已被移除，其功能由 `PathProgressTracker` 完全替代。本文档描述当前的路径进度管理架构。

## 1. 架构演进

### 旧架构（已废弃）

```
PathFollower        — 计算 LOS 制导误差
WaypointManager     — 管理航点序列、判定到达
QPMI                — 路径插值与最近点搜索

问题：
  - WaypointManager 基于欧氏距离判定航点到达，S 形路径中 AUV 切弯跳过航点
  - PathFollower 依赖外部提供 progress，但 progress 又依赖 QPMI 的 get_closest_u
  - 三个组件之间存在循环依赖
```

### 新架构

```
PathProgressTracker — 统一 progress + 航点判定 + LOS 制导
QPMI                — 纯几何曲线（path.eval, path.derivative）

PathProgressTracker 将 progress 作为唯一核心状态，
一切信息（航点通过、误差、制导）都由 progress 派生。
```

## 2. PathProgressTracker 设计

### 2.1 核心状态

`progress`（弧长参数 $u \in [0, 1]$）是唯一核心状态，严格单调递增。

### 2.2 搜索策略

每步在 `[prev_progress, prev_progress + margin]` 窗口内搜索最近点：
- **窗口约束**：防止搜索回退或跳段
- **margin**：由物理约束决定（AUV 速度 × dt / path_length），通常远小于 1.0
- **对 QPMI 的要求**：只需提供 `eval(u)` 和 `derivative(u)`，不再需要 `get_closest_u`

### 2.3 航点判定

航点通过由 `progress` 派生，不再依赖欧氏距离：

```python
while (self.waypoint_index < n_waypoints - 1 and
       self.progress >= self._waypoint_us[self.waypoint_index + 1]):
    self.waypoint_index += 1
    self.waypoint_just_passed = True
```

其中 `_waypoint_us` 是各航点在弧长参数上的位置（由 QPMI 路径生成时确定）。

### 2.4 完整接口

```python
class PathProgressTracker:
    def __init__(self, path, waypoint_us, lookahead_distance, cruise_speed, ...):
        ...

    def update(self, vehicle_position, vehicle_velocity, vehicle_attitude) -> Dict:
        """返回完整的跟踪状态字典"""

    # 属性 — 环境层直接使用
    @property progress          # float, [0, 1]
    @property cross_track_error # float
    @property altitude_error    # float
    @property heading_error     # float — 相对 LOS 方向
    @property pitch_error       # float — 相对 LOS 方向
    @property speed_error       # float — 归一化巡航速度误差
    @property waypoint_index    # int — 当前航点索引
    @property waypoint_just_passed  # bool — 本步是否刚通过航点
    @property n_waypoints       # int
    @property reached_goal      # bool — 是否到达终点
```

## 3. 使用示例

### PathFollowingEnv / TerrainFollowingEnv

```python
# _task_reset()
waypoints = generate_waypoints(...)
self.path = PathGenerator.generate(waypoints)
self.tracker = PathProgressTracker(
    path=self.path,
    waypoint_us=self.path.us,
    lookahead_distance=self._lookahead_distance,
    cruise_speed=self._cruise_speed,
)

# _update_task()
self.tracker.update(
    vehicle_position=self.vehicle.position,
    vehicle_velocity=self.vehicle.relative_velocity[:3],
    vehicle_attitude=self.vehicle.attitude,
)

# 各处直接读取 tracker 属性
if self.tracker.reached_goal:
    return True  # _is_terminated
if abs(self.tracker.cross_track_error) > max_error:
    return True  # _is_truncated
```

## 4. 与轨迹跟踪的对比

| 维度 | PathProgressTracker | TrajectoryTracker |
|------|--------------------|--------------------|
| 参数化 | 弧长 $u$ | 时间 $t$ |
| 进度驱动 | 由最近点搜索推进（单调） | 由仿真时间自然推进 |
| 航点概念 | 有（由 waypoint_us 定义） | 无 |
| LOS 制导 | 相同 | 相同 |
| 速度约束 | 自由（定速巡航可选） | 需跟踪 $v_d(t)$ |
| 使用环境 | PathFollowingEnv, TerrainFollowingEnv | TrajectoryTrackingEnv |

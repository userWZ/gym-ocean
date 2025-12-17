---
title: 航点管理
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: stable
author: Gym-Ocean Team
---

# 航点管理 (Waypoint Management)

`WaypointManager` 是导航系统中负责管理目标序列、判定目标达成以及切换目标的组件。

## 1. 核心功能

1.  **序列管理**：存储从起点到终点的有序航点列表。
2.  **进度跟踪**：维护当前激活的目标航点索引 (`current_waypoint_index`)。
3.  **到达检测**：根据接受半径 (`acceptance_radius`) 判断是否通过当前航点。
4.  **统计分析**：提供任务完成度 (`completion_ratio`)、已通过航点数等指标。

## 2. 判定逻辑对比

在 Gym-Ocean 中，存在两种判定 "到达航点" 的逻辑：

### 2.1 基于距离 (Distance-based)
*   **新版 `WaypointManager` 默认逻辑**
*   **通过条件**：`distance(vehicle_pos, target_wp) < acceptance_radius`
*   **优点**：直观、简单，不依赖路径形状。
*   **缺点**：如果两个航点距离很近，可能容易误判；不保证沿着特定路径到达。

### 2.2 基于参数 (Parameter-based)
*   **旧版部分代码逻辑**
*   **通过条件**：`current_path_s > waypoint_s`
*   **优点**：严格保证沿着路径的顺序。
*   **缺点**：依赖路径参数化算法 (`get_closest_u`)，计算相对昂贵。

### 2.3 混合策略 (推荐)
如果在复杂的弯曲路径中，可以结合两者：
*   先检查路径参数是否过了当前段。
*   再检查欧氏距离是否足够近。

## 3. WaypointManager 组件设计

```python
class WaypointManager:
    def __init__(self, waypoints, acceptance_radius=5.0):
        self.waypoints = waypoints
        self.acceptance_radius = acceptance_radius
        self.current_waypoint_index = 0
        self.waypoints_passed = []

    def update(self, vehicle_position):
        """
        更新状态，检查是否到达当前目标。
        如果到达，自动切换到下一个。
        """
        if self.finished:
            return self.get_status()

        target = self.waypoints[self.current_waypoint_index]
        dist = np.linalg.norm(vehicle_position - target)

        if dist < self.acceptance_radius:
            # 到达！
            self.waypoints_passed.append(self.current_waypoint_index)
            self.current_waypoint_index += 1
            if self.current_waypoint_index >= len(self.waypoints):
                self.finished = True
        
        return self.get_status()
```

## 4. 与 PathFollower 的配合

`WaypointManager` 和 `PathFollower` 是互补的：

*   **PathFollower** 关注 **"怎么走"** (How)：计算每一时刻的具体航向，保证不偏离连线。
*   **WaypointManager** 关注 **"去哪里"** (Where)：告诉 PathFollower 下一个目标是哪个点，或者是否该结束任务。

### 典型工作流
1.  `WaypointManager` 初始化一组航点。
2.  `PathGenerator` 基于这些航点生成平滑路径（如样条曲线）。
3.  在仿真循环中：
    *   `PathFollower` update: 计算偏离路径的误差。
    *   `WaypointManager` update: 检查是否到了某个关键节点（用于触发奖励、结束任务等）。

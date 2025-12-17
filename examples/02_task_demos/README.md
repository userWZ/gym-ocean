# 任务演示

本目录包含所有 AUV 任务的 PyVista 3D 可视化演示。

## 任务列表

| 任务 | 文件 | 说明 |
|------|------|------|
| PathFollowing | `path_following_demo.py` | 路径跟踪：沿预定义路径导航 |
| TerrainFollowing | `terrain_following_demo.py` | 地形跟踪：贴近海底地形飞行 |
| TrajectoryTracking | `trajectory_tracking_demo.py` | 轨迹跟踪：带时间约束的轨迹跟踪 |
| Hover | `hover_demo.py` | 悬停任务：定点保持 |
| Docking | `docking_demo.py` | 对接任务：与目标站对接 |
| DataCollection | `data_collection_demo.py` | 数据采集：访问传感器节点收集数据 |
| DynamicObstacles | `dynamic_obstacles_demo.py` | 动态障碍物避障 |

## 运行方式

### 运行单个 Demo

```bash
# 路径跟踪
python examples/02_task_demos/path_following_demo.py

# 地形跟踪
python examples/02_task_demos/terrain_following_demo.py

# 悬停任务
python examples/02_task_demos/hover_demo.py
```

### 运行所有 Demo

```bash
python examples/02_task_demos/run_all.py
```

## 输出

截图保存在 `output/` 目录下。

## 任务对比

### PathFollowing vs TrajectoryTracking

| 特性 | PathFollowing | TrajectoryTracking |
|------|---------------|-------------------|
| 参数化 | 弧长 (s) | 时间 (t) |
| 速度约束 | 无（恒定速度） | 有（变速跟踪） |
| 时间约束 | 无 | 有（必须准时到达） |
| 适用场景 | 巡逻、勘测 | 编队、对接 |

### Hover vs Docking

| 特性 | Hover | Docking |
|------|-------|---------|
| 目标 | 静止点 | 移动/静止站 |
| 精度要求 | 位置保持 | 位置+姿态对齐 |
| 阶段 | 单阶段 | 多阶段（接近→对齐→对接） |

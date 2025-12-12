# 任务可视化 Demo

本文件夹包含所有任务的 PyVista 3D 可视化演示。

## 任务列表

| 任务 | 文件 | 描述 |
|-----|------|------|
| PathFollowing | `path_following_demo.py` | 路径跟踪任务 |
| Hover | `hover_demo.py` | 悬停/定点保持任务 |
| Docking | `docking_demo.py` | 对接任务 |
| DataCollection | `data_collection_demo.py` | 数据采集任务 |
| TrajectoryTracking | `trajectory_tracking_demo.py` | 轨迹跟踪任务 |
| DynamicObstacles | `dynamic_obstacles_demo.py` | 动态障碍物 + 岩石地形 |

## 运行方式

### 运行单个 Demo
```bash
python examples/task_demos/path_following_demo.py
python examples/task_demos/hover_demo.py
# ...
```

### 运行所有 Demo
```bash
python examples/task_demos/run_all.py
```

## 输出

截图保存在 `examples/task_demos/output/` 目录下。

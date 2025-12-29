---
title: PyVista 可视化系统重构
version: 1.0.0
created: 2025-12-29
updated: 2025-12-29
author: Claude Code
status: published
---

# PyVista 可视化系统重构

## 概述

将 PyVista 3D 渲染器集成到 TaskVisualizer 插件体系，实现与 Matplotlib 渲染器一致的模块化架构。

## 背景

重构前，PyVistaRenderer 中包含 166 行硬编码的任务特定可视化逻辑（path_following, hover, docking, data_collection, trajectory_tracking），与 TaskVisualizer 插件体系完全分离，导致：
- 代码重复（Matplotlib 和 PyVista 各自实现相同逻辑）
- 维护困难（新增任务需同时修改两处）
- 架构不一致

## 改动内容

### 1. TaskVisualizer 基类扩展

**文件**: `gym_ocean/visualization/tasks/base.py`

新增 PyVista 3D 渲染接口：

```python
def add_pyvista_actors(plotter, env, colors) -> None
    """在 PyVista 场景中添加任务特定的 3D 元素"""

def update_pyvista_actors(plotter, env, actors, colors) -> Dict
    """更新 PyVista 场景中的动态元素"""

def get_pyvista_actor_names() -> List[str]
    """返回此任务管理的 PyVista actor 名称列表"""
```

### 2. PyVistaRenderer 重构

**文件**: `gym_ocean/visualization/renderers/pyvista_renderer.py`

- 修改 `_add_task_elements()` 方法使用 `get_visualizer(task_name)` 获取任务插件
- 调用插件的 `add_pyvista_actors()` 方法添加 3D 元素
- 移除 ~160 行硬编码的任务特定逻辑

**改动前**:
```python
def _add_task_elements(self, env) -> None:
    # 硬编码 PathFollowing 逻辑
    if hasattr(env, 'path') and env.path:
        # 20+ 行代码...

    # 硬编码 Hover 逻辑
    if hasattr(env, '_target_position'):
        # 20+ 行代码...

    # ... 其他任务
```

**改动后**:
```python
def _add_task_elements(self, env) -> None:
    task_viz = get_visualizer(env.task_name)
    if task_viz:
        task_viz.add_pyvista_actors(self.plotter, env, colors)
```

### 3. 任务可视化器更新

| 文件 | 新增方法 | 功能 |
|------|----------|------|
| `path_following.py` | `add_pyvista_actors()` | 路径曲线 + 航点标记 |
| `hover.py` | `add_pyvista_actors()` | 目标球 + 容差圆环 + 垂直标记杆 |
| `terrain_following.py` | `add_pyvista_actors()` | 路径 + 地形投影线 + 离地高度指示 |
| `docking.py` | `add_pyvista_actors()` | 对接站 + 进近锥 + 信标灯 |
| `data_collection.py` | `add_pyvista_actors()` | 传感器节点 + 采集范围 + 缓冲指示灯 |
| `trajectory_tracking.py` | `add_pyvista_actors()` | 参考轨迹 + 起终点标记 |

### 4. DataHistory 清理

**文件**: `gym_ocean/visualization/config.py`

- 移除 `hover_target` 兼容字段（直接使用 `task_data`）
- 移除注释中的"兼容旧接口"说明
- 清理不必要的兼容代码

## 架构改进

### 改动前

```
PyVistaRenderer._add_task_elements()
├── 硬编码 path_following 逻辑
├── 硬编码 hover 逻辑
├── 硬编码 docking 逻辑
├── 硬编码 data_collection 逻辑
└── 硬编码 trajectory_tracking 逻辑
```

### 改动后

```
PyVistaRenderer._add_task_elements()
└── TaskVisualizer.add_pyvista_actors()
    ├── PathFollowingVisualizer
    ├── HoverVisualizer
    ├── TerrainFollowingVisualizer
    ├── DockingVisualizer
    ├── DataCollectionVisualizer
    └── TrajectoryTrackingVisualizer
```

## 测试验证

```bash
# 所有文件编译检查通过
python3 -m py_compile gym_ocean/visualization/tasks/*.py

# 导入测试
from gym_ocean.visualization.tasks import (
    PathFollowingVisualizer, HoverVisualizer,
    DockingVisualizer, DataCollectionVisualizer,
    TrajectoryTrackingVisualizer, TerrainFollowingVisualizer,
)

# 方法检查
for viz_class in list_visualizers().values():
    assert hasattr(viz_class, 'add_pyvista_actors')
    assert hasattr(viz_class, 'get_pyvista_actor_names')
```

## 受影响文件

### 新增
- 无

### 修改
- `gym_ocean/visualization/tasks/base.py` - 新增 PyVista 方法
- `gym_ocean/visualization/renderers/pyvista_renderer.py` - 使用插件系统，移除硬编码逻辑
- `gym_ocean/visualization/tasks/path_following.py` - 添加 PyVista 支持
- `gym_ocean/visualization/tasks/hover.py` - 添加 PyVista 支持
- `gym_ocean/visualization/tasks/terrain_following.py` - 添加 PyVista 支持
- `gym_ocean/visualization/tasks/docking.py` - 添加 PyVista 支持
- `gym_ocean/visualization/tasks/data_collection.py` - 添加 PyVista 支持
- `gym_ocean/visualization/tasks/trajectory_tracking.py` - 添加 PyVista 支持
- `gym_ocean/visualization/config.py` - 清理兼容代码

### 删除
- 无

## 后续工作

- [ ] 抽取 AUV 几何模型到独立模块（Matplotlib 和 PyVista 共享）
- [ ] 添加动态 actor 更新支持（用于 DataCollection 指示灯动画）
- [ ] 统一颜色配置系统（避免硬编码）

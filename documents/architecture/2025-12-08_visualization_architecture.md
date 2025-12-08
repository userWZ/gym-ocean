# Gym-Ocean 可视化系统架构文档

**日期**: 2025-12-08
**版本**: 1.0
**作者**: Claude Code

---

## 目录

1. [概述](#概述)
2. [架构设计](#架构设计)
3. [核心接口](#核心接口)
4. [任务可视化器](#任务可视化器)
5. [可复用组件](#可复用组件)
6. [使用指南](#使用指南)
7. [扩展指南](#扩展指南)

---

## 概述

Gym-Ocean 可视化系统采用模块化设计，为每种任务提供专门的可视化器，同时提供可复用的渲染组件。系统基于 Matplotlib 构建，支持 2D 和 3D 可视化。

### 设计目标

1. **任务特定**: 每种任务有专门的可视化逻辑
2. **模块化**: 组件可独立使用和组合
3. **可扩展**: 易于添加新的任务可视化器
4. **一致性**: 统一的接口和视觉风格

### 目录结构

```
gym_ocean/visualization/
├── __init__.py                    # 模块入口，统一导出接口
├── base.py                        # 共享工具、颜色配置、绘图基元
├── tasks/                         # 任务特定可视化器
│   ├── __init__.py                # 注册表和工厂函数
│   ├── base.py                    # TaskVisualizer 抽象基类
│   ├── path_following.py          # PathFollowingVisualizer
│   ├── hover.py                   # HoverVisualizer
│   ├── trajectory_tracking.py     # TrajectoryTrackingVisualizer
│   ├── docking.py                 # DockingVisualizer
│   └── area_coverage.py           # AreaCoverageVisualizer
└── components/                    # 可复用渲染组件
    ├── __init__.py
    ├── vehicle.py                 # VehicleRenderer (车辆渲染)
    ├── ocean.py                   # OceanRenderer (海洋环境渲染)
    └── metrics.py                 # MetricsPanel (指标面板)
```

---

## 架构设计

### 设计模式

#### 1. 策略模式 (Strategy Pattern)

每个任务可视化器实现相同的抽象接口，可以在运行时动态选择：

```
┌─────────────────────┐
│   TaskVisualizer    │  ← 抽象基类
│     (abstract)      │
└─────────┬───────────┘
          │
    ┌─────┼─────┬─────────┬──────────┬──────��─────┐
    │     │     │         │          │            │
    ▼     ▼     ▼         ▼          ▼            ▼
┌───────┐┌─────┐┌──────────┐┌────────┐┌────────────┐
│ Path  ││Hover││Trajectory││Docking ││AreaCoverage│
│Follow.││     ││ Tracking ││        ││            │
└───────┘└─────┘└──────────┘└────────┘└────────────┘
```

#### 2. 注册表模式 (Registry Pattern)

通过注册表管理所有可视化器，支持动态注册和查找：

```python
TASK_VISUALIZERS: Dict[str, Type[TaskVisualizer]] = {
    'path_following': PathFollowingVisualizer,
    'hover': HoverVisualizer,
    'trajectory_tracking': TrajectoryTrackingVisualizer,
    'docking': DockingVisualizer,
    'area_coverage': AreaCoverageVisualizer,
}
```

#### 3. 组合模式 (Composition)

任务可视化器组合使用通用组件：

```
┌─────────────────────────────────────┐
│        TaskVisualizer               │
│  ┌─────────────────────────────┐   │
│  │     VehicleRenderer         │   │
│  └─────────────────────────────┘   │
│  ┌─────────────────────────────┐   │
│  │     OceanRenderer           │   │
│  └─────────────────────────────┘   │
│  ┌─────────────────────────────┐   │
│  │     MetricsPanel            │   │
│  └─────────────────────────────┘   │
└─────────────────────────────────────┘
```

### 数据流

```
Environment State
       │
       ▼
┌──────────────────┐
│ get_task_visualizer() │ ← 根据任务类型获取可视化器
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  TaskVisualizer  │
│  ┌────────────┐  │
│  │ draw_3d()  │──┼──► 3D 视图
│  ├────────────┤  │
│  │draw_top()  │──┼──► 俯视图
│  ├────────────┤  │
│  │draw_side() │──┼──► 侧视图
│  ├────────────┤  │
│  │draw_info() │──┼──► 信息面板
│  └────────────┘  │
└──────────────────┘
```

---

## 核心接口

### TaskVisualizer 抽���基类

**文件**: `gym_ocean/visualization/tasks/base.py`

```python
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class TaskVisualizer(ABC):
    """
    任务可视化器抽象基类。

    所有任务特定的可视化器必须继承此类并实现抽象方法。
    """

    task_name: str = "unknown"  # 任务名称标识

    # 默认颜色配置
    DEFAULT_COLORS = {
        'target': '#ef4444',      # 红色 - 目标点
        'tolerance': '#22c55e',   # 绿色 - 容差范围
        'path': '#3b82f6',        # 蓝色 - 路径
        'trajectory': '#8b5cf6',  # 紫色 - 轨迹
        'waypoint': '#f59e0b',    # 橙色 - 航点
        'error': '#dc2626',       # 深红 - 误差
        'success': '#10b981',     # 翠绿 - 成功
        'warning': '#f59e0b',     # 橙色 - 警告
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        初始化可视化器。

        Args:
            config: 可选的配置字典，用于覆盖默认设置
        """
        self.config = config or {}
        self.colors = {**self.DEFAULT_COLORS, **self.config.get('colors', {})}

    @abstractmethod
    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """
        在 3D 坐标轴上绘制任务特定元素。

        Args:
            ax: Matplotlib 3D 坐标轴
            env: 环境实例
            **kwargs: 额外参数
        """
        pass

    @abstractmethod
    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        在俯视图 (XY 平面) 上绘制任务特定元素。

        Args:
            ax: Matplotlib 2D 坐标轴
            env: 环境实例
            **kwargs: 额外参数
        """
        pass

    @abstractmethod
    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        在侧视图 (XZ 平面) 上绘制任务特定元素。

        Args:
            ax: Matplotlib 2D 坐标轴
            env: 环境实例
            **kwargs: 额外参数
        """
        pass

    @abstractmethod
    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        绘制任务信息面板。

        Args:
            ax: Matplotlib 2D 坐标轴
            env: 环境实例
            **kwargs: 额外参数
        """
        pass

    def draw_metrics(self, ax: plt.Axes, env: Any, history: Dict, **kwargs) -> None:
        """
        绘制任务特定指标图表。

        Args:
            ax: Matplotlib 2D 坐标轴
            env: 环境实例
            history: 历史数据字典
            **kwargs: 额外参数
        """
        pass  # 可选实现

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """
        获取任务状态信息。

        Args:
            env: 环境实例

        Returns:
            包含任务状态的字典
        """
        return {}

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """
        获取可视化边界。

        Args:
            env: 环境实例

        Returns:
            边界字典 {'x': (min, max), 'y': (min, max), 'z': (min, max)}
        """
        return None

    # ========== 辅助方法 ==========

    def _draw_target_marker_3d(
        self, ax: Axes3D, position: np.ndarray,
        color: str = None, size: int = 200, marker: str = '*'
    ) -> None:
        """绘制 3D 目标标记"""
        ax.scatter(
            position[0], position[1], position[2],
            c=color or self.colors['target'],
            s=size, marker=marker, edgecolors='white',
            linewidths=2, zorder=10, label='Target'
        )

    def _draw_tolerance_sphere(
        self, ax: Axes3D, center: np.ndarray, radius: float,
        color: str = None, alpha: float = 0.2
    ) -> None:
        """绘制容差球体"""
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 15)
        x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(
            x, y, z,
            color=color or self.colors['tolerance'],
            alpha=alpha
        )

    def _draw_tolerance_circle(
        self, ax: plt.Axes, center: Tuple[float, float], radius: float,
        color: str = None, linestyle: str = '--'
    ) -> None:
        """绘制容差圆"""
        circle = plt.Circle(
            center, radius,
            fill=False,
            color=color or self.colors['tolerance'],
            linestyle=linestyle,
            linewidth=2
        )
        ax.add_patch(circle)
```

### 注册表和工厂函数

**文件**: `gym_ocean/visualization/tasks/__init__.py`

```python
from typing import Dict, Type, Optional, List

# 任务可视化器注册表
TASK_VISUALIZERS: Dict[str, Type[TaskVisualizer]] = {}

def register_task_visualizer(task_name: str):
    """
    装饰器：注册任务可视化器。

    用法:
        @register_task_visualizer('my_task')
        class MyTaskVisualizer(TaskVisualizer):
            ...
    """
    def decorator(cls: Type[TaskVisualizer]):
        TASK_VISUALIZERS[task_name] = cls
        return cls
    return decorator

def get_task_visualizer(
    task_name: str,
    config: Optional[Dict] = None
) -> TaskVisualizer:
    """
    工厂函数：获取任务可视化器实例。

    Args:
        task_name: 任务名称
        config: 可选配置

    Returns:
        TaskVisualizer 实例

    Raises:
        KeyError: 如果任务名称未注册
    """
    if task_name not in TASK_VISUALIZERS:
        available = list(TASK_VISUALIZERS.keys())
        raise KeyError(
            f"Unknown task: '{task_name}'. "
            f"Available: {available}"
        )
    return TASK_VISUALIZERS[task_name](config)

def list_task_visualizers() -> List[str]:
    """列出所有已注册的任务可视化器名称。"""
    return list(TASK_VISUALIZERS.keys())
```

---

## 任务可视化器

### 1. PathFollowingVisualizer - 路径跟踪

**文件**: `gym_ocean/visualization/tasks/path_following.py`

#### 功能特性

| 特性 | 说明 |
|------|------|
| 3D 参考路径 | 渐变色路径线，支持 NED 坐标系 |
| 航点标记 | 球形标记带编号，区分已到达/未到达 |
| 当前段高亮 | 高亮显示当前跟踪的路径段 |
| 横向偏��指示 | 从车辆到路径的垂直线 |
| 前视点标记 | 路径跟踪算法的前视点 |
| 进度显示 | 路径完成百分比 |

#### 信息面板

```
Path Following Status
═══════════════════════════
Progress:     45.2%
Cross-track:  1.23 m
Heading err:  5.7°
Waypoint:     3/10
```

#### 核心实现

```python
@register_task_visualizer('path_following')
class PathFollowingVisualizer(TaskVisualizer):
    task_name = "path_following"

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        task = env.task
        path = task.path

        # 绘制完整路径 (渐变色)
        n_points = len(path)
        colors = plt.cm.viridis(np.linspace(0, 1, n_points - 1))
        for i in range(n_points - 1):
            ax.plot3D(
                [path[i, 0], path[i+1, 0]],
                [path[i, 1], path[i+1, 1]],
                [path[i, 2], path[i+1, 2]],
                color=colors[i], linewidth=3
            )

        # 绘制航点
        for i, wp in enumerate(path):
            color = '#22c55e' if i <= task.current_waypoint else '#f59e0b'
            ax.scatter(*wp, c=color, s=100, marker='o')
            ax.text(wp[0], wp[1], wp[2] + 2, f'{i}', fontsize=8)

        # 绘制横向偏差指示线
        if hasattr(task, 'closest_point'):
            vehicle_pos = env.vehicle.position
            closest = task.closest_point
            ax.plot3D(
                [vehicle_pos[0], closest[0]],
                [vehicle_pos[1], closest[1]],
                [vehicle_pos[2], closest[2]],
                'r--', linewidth=2, label=f'CTE: {task.cross_track_error:.2f}m'
            )
```

---

### 2. HoverVisualizer - 悬停/定点保持

**文件**: `gym_ocean/visualization/tasks/hover.py`

#### 功能特性

| 特性 | 说明 |
|------|------|
| 目标点标记 | 星形标记 + 十字准心 |
| 容差球体/圆 | 3D 半透明球体，2D 虚线圆 |
| 位置误差线 | 从车辆到目标的连线 |
| 稳定性进度 | 环形进度条显示保持时间 |
| 误差历史 | 位置误差随时间变化曲线 |

#### 信息面板

```
Hover Status
═══════════════════════════
Position err: 0.45 m
Velocity:     0.12 m/s
Stable time:  45/100 steps
Progress:     45.0%
Status:       STABLE ✓
```

#### 核心实现

```python
@register_task_visualizer('hover')
class HoverVisualizer(TaskVisualizer):
    task_name = "hover"

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        task = env.task
        target = task.target_position
        tolerance = task.position_tolerance

        # 绘制目标点
        self._draw_target_marker_3d(ax, target)

        # 绘制容差球体
        self._draw_tolerance_sphere(ax, target, tolerance)

        # 绘制位置误差线
        vehicle_pos = env.vehicle.position
        ax.plot3D(
            [vehicle_pos[0], target[0]],
            [vehicle_pos[1], target[1]],
            [vehicle_pos[2], target[2]],
            'r--', linewidth=2,
            label=f'Error: {task.position_error:.2f}m'
        )

        # 绘制十字准心
        size = tolerance * 1.5
        ax.plot3D([target[0]-size, target[0]+size], [target[1], target[1]], [target[2], target[2]], 'r-', alpha=0.5)
        ax.plot3D([target[0], target[0]], [target[1]-size, target[1]+size], [target[2], target[2]], 'r-', alpha=0.5)
```

---

### 3. TrajectoryTrackingVisualizer - 轨迹跟踪

**文件**: `gym_ocean/visualization/tasks/trajectory_tracking.py`

#### 功能特性

| 特性 | 说明 |
|------|------|
| 时间参数化轨迹 | 渐变色显示时间进度 |
| 时间标签 | 轨迹上的时间标注 (0s, 10s, ...) |
| 期望位置标记 | 当前时刻的期望位置 (移动目标) |
| 速度矢量 | 期望速度方向箭头 |
| 位置/速度误差 | 同时显示位置和速度跟踪误差 |
| 时间进度条 | 轨迹时间完成百分比 |

#### 信息面板

```
Trajectory Tracking Status
═══════════════════════════
Time:         15.2 / 100.0 s
Position err: 0.82 m
Velocity err: 0.15 m/s
Progress:     15.2%
```

#### 时间轨迹 vs 几何路径

```
几何路径 (Path Following):
  p(s), s ∈ [0, L]  # s 是路径参数 (弧长)

时间轨迹 (Trajectory Tracking):
  p(t), t ∈ [0, T]  # t 是时间
  v(t) = dp/dt       # 期望速度
```

---

### 4. DockingVisualizer - 对接

**文件**: `gym_ocean/visualization/tasks/docking.py`

#### 功能特性

| 特性 | 说明 |
|------|------|
| 对接站模型 | 3D 圆柱体 + 入口标记 |
| 对齐扇形 | 显示有效对接角度范围 |
| 接近走廊 | 理想接近路径锥形区域 |
| 阶段颜色 | 不同对接阶段用不同颜色 |
| 对齐指示器 | 当前姿态与目标姿态对比 |
| 距离圆环 | 对接距离阈值可视化 |

#### 对接阶段

```
APPROACH → ALIGNMENT → FINAL → DOCKED
  (蓝)      (橙)       (黄)    (绿)
```

#### 信息面板

```
Docking Status
═══════════════════════════
Phase:        ALIGNMENT
Distance:     3.45 m
Alignment:    8.2° / 10.0°
Progress:     65.0%
```

#### 核心实现

```python
@register_task_visualizer('docking')
class DockingVisualizer(TaskVisualizer):
    task_name = "docking"

    PHASE_COLORS = {
        'approach': '#3b82f6',    # 蓝
        'alignment': '#f59e0b',   # 橙
        'final': '#eab308',       # 黄
        'docked': '#22c55e',      # 绿
    }

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        task = env.task
        dock_pos = task.docking_position
        dock_heading = task.docking_heading

        # 绘制对接站 (圆柱体)
        self._draw_docking_station_3d(ax, dock_pos, dock_heading)

        # 绘制对齐扇形
        self._draw_alignment_wedge(
            ax, dock_pos, dock_heading,
            task.alignment_threshold
        )

        # 绘制接近走廊
        self._draw_approach_corridor(
            ax, dock_pos, dock_heading,
            length=20.0, cone_angle=15.0
        )

        # 绘制距离圆环
        self._draw_distance_rings(
            ax, dock_pos,
            [task.docking_distance, 5.0, 10.0]
        )
```

---

### 5. AreaCoverageVisualizer - 区域覆盖

**文件**: `gym_ocean/visualization/tasks/area_coverage.py`

#### 功能特性

| 特性 | 说明 |
|------|------|
| 覆盖网格热图 | 红(未覆盖) → 黄(部分) → 绿(完全) |
| 传感器足迹 | 当前传感器覆盖范围圆 |
| 区域边界 | 任务区域边界框 |
| 覆盖进度条 | 覆盖���百分比 |
| 重访热图 | 显示重复访问区域 (可选) |
| 效率指标 | 覆盖效率 = 覆盖面积 / 行程距离 |

#### 颜色映射

```python
from matplotlib.colors import LinearSegmentedColormap

COVERAGE_CMAP = LinearSegmentedColormap.from_list(
    'coverage',
    [(0.0, '#fee2e2'),   # 红色 - 未覆盖
     (0.5, '#fef3c7'),   # 黄色 - 部分覆盖
     (1.0, '#bbf7d0')],  # 绿色 - 完全覆盖
    N=256
)
```

#### 信息面板

```
Area Coverage Status
═══════════════════════════
Coverage:     72.5% / 95.0%
Cells:        145 / 200
Revisits:     12
Efficiency:   0.85
Distance:     234.5 m
```

#### 核心实现

```python
@register_task_visualizer('area_coverage')
class AreaCoverageVisualizer(TaskVisualizer):
    task_name = "area_coverage"

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        task = env.task
        coverage_map = task.coverage_map
        bounds = task.bounds

        # 绘制覆盖网格热图
        coverage_grid = coverage_map.get_coverage_grid()
        im = ax.imshow(
            coverage_grid.T,
            extent=[bounds[0], bounds[1], bounds[2], bounds[3]],
            origin='lower',
            cmap=self.COVERAGE_CMAP,
            alpha=0.7,
            vmin=0, vmax=1
        )

        # 绘制区域边界
        self._draw_bounds_2d(ax, bounds)

        # 绘制传感器足迹
        vehicle_pos = env.vehicle.position
        sensor_radius = task.sensor_radius
        circle = plt.Circle(
            (vehicle_pos[0], vehicle_pos[1]),
            sensor_radius,
            fill=False,
            color='cyan',
            linestyle='--',
            linewidth=2,
            label='Sensor footprint'
        )
        ax.add_patch(circle)

        # 颜色条
        plt.colorbar(im, ax=ax, label='Coverage')
```

---

## 可复用组件

### VehicleRenderer - 车辆渲染器

**文件**: `gym_ocean/visualization/components/vehicle.py`

#### 功能

- 2D/3D 车辆形状渲染
- 航向指示器
- 速度矢量
- 轨迹历史记录

#### 配置参数

```python
DEFAULT_CONFIG = {
    'vehicle_color': '#f59e0b',       # 橙色
    'trajectory_color': '#dc2626',     # 红色
    'velocity_color': '#3b82f6',       # 蓝色
    'vehicle_length': 2.0,             # 米
    'vehicle_width': 0.8,              # 米
    'trajectory_max_points': 500,
    'trajectory_linewidth': 2.0,
    'show_velocity': True,
    'velocity_scale': 2.0,
}
```

#### 使用示例

```python
from gym_ocean.visualization.components import VehicleRenderer

renderer = VehicleRenderer(config={
    'vehicle_color': '#10b981',
    'show_velocity': True,
})

# 更新轨迹
renderer.update(env.vehicle.position)

# 渲染
renderer.draw_3d(ax3d, position, attitude, velocity)
renderer.draw_top_view(ax2d, position, attitude, velocity)
renderer.draw_side_view(ax2d, position, attitude, velocity)

# 获取轨迹历史
trajectory = renderer.get_trajectory()  # np.ndarray (N, 3)
```

---

### OceanRenderer - 海洋环境渲染器

**文件**: `gym_ocean/visualization/components/ocean.py`

#### 功能

- 水面渲染
- 海流场可视化
- 海底地形
- 障碍物渲染

#### 配置参数

```python
DEFAULT_CONFIG = {
    'water_surface_color': '#60a5fa',
    'water_surface_alpha': 0.2,
    'current_color': '#0891b2',
    'terrain_color': '#6b7280',
    'obstacle_color': '#7c3aed',
    'current_scale': 5.0,
    'show_water_surface': True,
    'show_currents': True,
    'current_grid_resolution': 10,
}
```

#### 使用示例

```python
from gym_ocean.visualization.components import OceanRenderer

renderer = OceanRenderer(config={
    'show_currents': True,
    'current_grid_resolution': 15,
})

bounds = {'x': (-50, 50), 'y': (-50, 50), 'z': (-50, 0)}

# 渲染海洋环境
renderer.draw_water_surface_3d(ax3d, bounds)
renderer.draw_current_field_3d(ax3d, ocean_model, bounds)
renderer.draw_current_field_2d(ax2d, ocean_model, bounds, view='xy')
renderer.draw_terrain_3d(ax3d, terrain, bounds)
renderer.draw_terrain_profile(ax2d, terrain, bounds)
renderer.draw_obstacles_3d(ax3d, obstacles)
renderer.draw_obstacles_2d(ax2d, obstacles, view='xy')
```

---

### MetricsPanel - 指标面板

**文件**: `gym_ocean/visualization/components/metrics.py`

#### 功能

- 位置时序图
- 速度时序图
- 奖励/成本追踪
- 自定义指标
- 统计摘要

#### 配置参数

```python
DEFAULT_CONFIG = {
    'position_color': '#3b82f6',    # 蓝
    'velocity_color': '#22c55e',    # 绿
    'reward_color': '#f59e0b',      # 橙
    'cost_color': '#ef4444',        # 红
    'line_width': 1.5,
    'grid_alpha': 0.3,
}
```

#### 使用示例

```python
from gym_ocean.visualization.components import MetricsPanel

panel = MetricsPanel()

# 在仿真循环中更新
panel.update(
    time=env.time,
    position=env.vehicle.position,
    velocity=env.vehicle.velocity,
    reward=reward,
    cost=info.get('cost'),
    cross_track_error=info.get('cross_track_error'),  # 自定义指标
)

# 绘制图表
panel.draw_position(ax, component='all')      # x, y, z
panel.draw_velocity(ax, component='magnitude')
panel.draw_rewards(ax, show_cumulative=True)
panel.draw_costs(ax, show_cumulative=True)
panel.draw_custom_metric(ax, 'cross_track_error', color='purple')
panel.draw_summary_text(ax)

# 获取历史数据
history = panel.get_history()
# {'time': array, 'position': array, 'velocity': array, ...}

# 重置
panel.reset()
```

---

## 使用指南

### 基础用法

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from gym_ocean.visualization import (
    get_task_visualizer,
    list_task_visualizers,
    VehicleRenderer,
    OceanRenderer,
    MetricsPanel,
)

# 查看可用可视化器
print(list_task_visualizers())
# ['path_following', 'hover', 'trajectory_tracking', 'docking', 'area_coverage']

# 创建图形
fig = plt.figure(figsize=(18, 10))
ax3d = fig.add_subplot(221, projection='3d')
ax_top = fig.add_subplot(222)
ax_side = fig.add_subplot(223)
ax_info = fig.add_subplot(224)

# 获取任务可视化器
viz = get_task_visualizer(env.task.name)

# 创建组件渲染器
vehicle_renderer = VehicleRenderer()
ocean_renderer = OceanRenderer()
metrics = MetricsPanel()

# 渲染
vehicle_renderer.update(env.vehicle.position)
vehicle_renderer.draw_3d(ax3d, env.vehicle.position, env.vehicle.attitude)

ocean_renderer.draw_water_surface_3d(ax3d, bounds)

viz.draw_3d(ax3d, env)
viz.draw_top_view(ax_top, env)
viz.draw_side_view(ax_side, env)
viz.draw_info_panel(ax_info, env)

plt.tight_layout()
plt.show()
```

### 与环境集成

```python
import gymnasium as gym

# 创建环境 (render_mode='human' 自动使用可视化)
env = gym.make('Ocean-PathFollowing-v0', render_mode='human')

obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()  # 自动调用对应的 TaskVisualizer
    if terminated or truncated:
        break
env.close()
```

### 实时仿真可视化

```python
import matplotlib.pyplot as plt
from gym_ocean.visualization import get_task_visualizer, VehicleRenderer, MetricsPanel

# 创建环境
env = gym.make('Ocean-Hover-v0')

# 初始化可视化
viz = get_task_visualizer('hover')
vehicle = VehicleRenderer()
metrics = MetricsPanel()

# 设置交互模式
plt.ion()
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

obs, info = env.reset()

for step in range(1000):
    action = agent.get_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    # 更新数据
    vehicle.update(env.vehicle.position)
    metrics.update(env.time, env.vehicle.position, env.vehicle.velocity, reward)

    # 每 10 步更新可视化
    if step % 10 == 0:
        for ax in axes.flat:
            ax.clear()

        viz.draw_top_view(axes[0, 0], env)
        vehicle.draw_top_view(axes[0, 0], env.vehicle.position, env.vehicle.attitude)

        viz.draw_side_view(axes[0, 1], env)
        vehicle.draw_side_view(axes[0, 1], env.vehicle.position, env.vehicle.attitude)

        viz.draw_info_panel(axes[1, 0], env)
        metrics.draw_position(axes[1, 1])

        plt.pause(0.01)

    if terminated or truncated:
        break

plt.ioff()
plt.show()
```

---

## 扩展指南

### 添加新的任务可视化器

1. **创建��视化器类文件**:

```python
# gym_ocean/visualization/tasks/my_task.py

from typing import Any, Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer
from . import register_task_visualizer

@register_task_visualizer('my_task')
class MyTaskVisualizer(TaskVisualizer):
    """自定义任务可视化器"""

    task_name = "my_task"

    # 任务特定颜色
    TASK_COLORS = {
        'primary': '#8b5cf6',
        'secondary': '#06b6d4',
    }

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.colors.update(self.TASK_COLORS)

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """实现 3D 绘图"""
        task = env.task

        # 绘制任务特定元素
        # ...

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """实现俯视图"""
        # ...

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """实现侧视图"""
        # ...

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """实现信息面板"""
        ax.axis('off')

        task = env.task
        lines = [
            "My Task Status",
            "=" * 25,
            f"Metric 1: {task.metric1:.2f}",
            f"Metric 2: {task.metric2:.2f}",
        ]

        ax.text(
            0.05, 0.95,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace',
        )
```

2. **在 `__init__.py` 中导入**:

```python
# gym_ocean/visualization/tasks/__init__.py

from .my_task import MyTaskVisualizer

__all__ = [
    # ...
    'MyTaskVisualizer',
]
```

3. **使用新可视化器**:

```python
from gym_ocean.visualization import get_task_visualizer

viz = get_task_visualizer('my_task')
viz.draw_3d(ax, env)
```

### 自定义组件

```python
from gym_ocean.visualization.components import VehicleRenderer

class MyVehicleRenderer(VehicleRenderer):
    """自定义车辆渲染器"""

    def __init__(self, config=None):
        super().__init__(config)
        # 添加自定义配置
        self.config['show_sensors'] = True

    def draw_3d(self, ax, position, attitude, velocity=None, **kwargs):
        # 调用父类方法
        super().draw_3d(ax, position, attitude, velocity, **kwargs)

        # 添加自定义渲染
        if self.config['show_sensors']:
            self._draw_sensor_beams(ax, position, attitude)

    def _draw_sensor_beams(self, ax, position, attitude):
        """绘制传感器波束"""
        # 自定义实现
        pass
```

---

## 支持状态总结

| 任务 | 3D视图 | 俯视图 | 侧视图 | 信息面板 | 指标图表 |
|------|--------|--------|--------|----------|----------|
| Path Following | ✅ | ✅ | ✅ | ✅ | ✅ |
| Hover | ✅ | ✅ | ✅ | ✅ | ✅ |
| Trajectory Tracking | ✅ | ✅ | ✅ | ✅ | ✅ |
| Docking | ✅ | ✅ | ✅ | ✅ | ✅ |
| Area Coverage | ✅ | ✅ | ✅ | ✅ | ✅ |

---

**文档版本**: 1.0
**最后更新**: 2025-12-08
**维护者**: Gym-Ocean Team

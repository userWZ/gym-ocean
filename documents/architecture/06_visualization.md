---
title: 可视化模块
version: 2.1.0
created: 2025-12-17
updated: 2026-03-26
author: Claude Code
status: published
---

# 可视化模块

`visualization/` 模块提供环境渲染和分析功能，采用模块化的插件架构。

## 模块结构

```
visualization/
├── config.py                      # VisualizationConfig, DataHistory
├── renderers/
│   ├── pyvista_renderer.py        # PyVista 3D 渲染
│   └── matplotlib_renderer.py     # Matplotlib 2D/3D 渲染
└── tasks/
    ├── __init__.py                 # 插件注册系统
    ├── base.py                     # TaskVisualizer 抽象基类
    ├── path_following.py           # PathFollowingVisualizer
    ├── hover.py                    # HoverVisualizer
    ├── terrain_following.py        # TerrainFollowingVisualizer
    ├── docking.py                  # DockingVisualizer
    ├── data_collection.py          # DataCollectionVisualizer
    ├── trajectory_tracking.py      # TrajectoryTrackingVisualizer
    ├── waypoint_nav.py             # WaypointNavVisualizer
    └── depth_tracking.py           # DepthTrackingVisualizer
```

---

## 架构设计

### TaskVisualizer 插件系统

每个任务环境都有对应的可视化器，通过 `@register()` 装饰器注册：

```python
from gym_ocean.visualization.tasks import TaskVisualizer, register

@register('path_following')
class PathFollowingVisualizer(TaskVisualizer):
    @property
    def task_name(self) -> str:
        return 'path_following'
```

### 注册表 API

| 函数 | 用途 |
|------|------|
| `@register(task_name)` | 装饰器：注册任务可视化器 |
| `get_visualizer(task_name)` | 获取已注册的可视化器实例 |
| `list_visualizers()` | 列出所有已注册的可视化器 |

### 获取可视化器

```python
from gym_ocean.visualization.tasks import get_visualizer, list_visualizers

# 获取特定任务的可视化器
viz = get_visualizer('path_following')

# 列出所有已注册的可视化器
for name, viz_class in list_visualizers().items():
    print(f"{name}: {viz_class.__name__}")
```

---

## TaskVisualizer 接口

### 静态元素绘制 (用于 plot_initial_state)

| 方法 | 用途 |
|------|------|
| `draw_3d_elements(ax, env, colors)` | 在 3D 视图中绘制任务元素 |
| `draw_2d_elements(ax, env, colors, view)` | 在 2D 视图中绘制任务元素 |
| `get_info_lines(env)` | 返回信息面板文本 |

### 动态数据收集 (用于 rollout)

| 方法 | 用途 |
|------|------|
| `collect_step_data(env, action)` | 收集任务特定数据 |
| `get_error_data(env)` | 获取误差数据 |
| `get_error_labels()` | 返回误差标签 |

### Rollout 结果图表

| 方法 | 用途 |
|------|------|
| `get_custom_plot_names()` | 声明自定义图表名称 |
| `plot_custom_figure(name, data, save_path)` | 绘制自定义图表 |
| `customize_trajectory_plot(ax, data, colors)` | 自定义 3D 轨迹图 |
| `customize_error_plot(axes, data)` | 自定义误差图 |
| `get_summary_stats(data)` | 计算汇总统计 |

### PyVista 3D 渲染

| 方法 | 用途 |
|------|------|
| `add_pyvista_actors(plotter, env, colors)` | 添加 3D 元素到场景 |
| `update_pyvista_actors(plotter, env, actors, colors)` | 更新动态元素 |
| `get_pyvista_actor_names()` | 返回管理的 actor 名称 |

---

## 标准图表 (所有任务共有)

由 `AUVVisualizer.plot_rollout_results()` 自动生成：

| 图表 | 说明 | 数据来源 |
|------|------|----------|
| **0. 3D 轨迹图** | AUV 轨迹 vs 参考路径 | `history.position` |
| **1. 状态历史** | 位置/速度/姿态 vs 时间 | `history.{position,velocity,attitude}` |
| **2. 控制历史** | 动作/执行器 vs 时间 | `history.{action,actuators}` |
| **3. 误差历史** | 任务误差曲线 | `history.errors` |
| **4. 摘要统计** | 奖励/速度/误差分布 | `history.cumulative_reward` |

---

## 各任务的可视化配置

### PathFollowing (路径跟踪)

**文件**: `tasks/path_following.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | 无 |
| 误差指标 | `cross_track`, `heading`, `pitch` |
| 3D 元素 | 路径曲线 (虚线), 航点 (三角形) |
| PyVista 元素 | 路径样条曲线, 航点球体 |

### Hover (悬停)

**文件**: `tasks/hover.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | `position_convergence` - 位置收敛图 |
| 误差指标 | `position_error`, `velocity`, `attitude_error` |
| 3D 元素 | 目标点 (星), 容差球 (线框), 容差圆环 |
| PyVista 元素 | 目标球体, 多层圆环, 垂直标记杆 |

### TerrainFollowing (地形跟踪)

**文件**: `tasks/terrain_following.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | `terrain_clearance_history` - 离地高度历史 |
| 任务数据 | `terrain_clearance`, `seafloor_z` |
| 误差指标 | `cross_track`, `heading`, `pitch` |
| 3D 元素 | 路径, 航点, 地形投影线, 离地高度指示线 |
| PyVista 元素 | 路径, 航点, 地形投影线, 垂直指示线 |

### Docking (对接)

**文件**: `tasks/docking.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | 无 |
| 误差指标 | `distance`, `angle_error`, `velocity` |
| 3D 元素 | 对接站 (圆柱), 对接口, 进近锥, 信标灯 |
| PyVista 元素 | 对接站主体, 对接口, 进近锥, 信标灯 |

### DataCollection (数据采集)

**文件**: `tasks/data_collection.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | `collection_progress` - 采集进度图 |
| 任务数据 | `collected_count`, `target_node_idx`, `collection_progress` |
| 误差指标 | `distance_to_target`, `in_range`, `progress` |
| 3D 元素 | 传感器节点, 采集范围球, 缓冲指示灯 |
| PyVista 元素 | 传感器模型 (底座+主体+天线), 采集范围, 指示灯 |

### TrajectoryTracking (轨迹跟踪)

**文件**: `tasks/trajectory_tracking.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | 无 |
| 误差指标 | `cross_track`, `heading`, `pitch` |
| 3D 元素 | 参考轨迹 (紫色虚线), 起点 (绿), 终点 (红) |
| PyVista 元素 | 参考轨迹线, 起点球体, 终点球体 |

### WaypointNav (航点导航)

**文件**: `tasks/waypoint_nav.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | 无 |
| 误差指标 | `distance_to_wp`, `heading_error`, `reserved` |
| 3D 元素 | 航点 (三角形), 航点连线 (虚线) |

### DepthTracking (深度跟踪)

**文件**: `tasks/depth_tracking.py`

| 项目 | 内容 |
|------|------|
| 自定义图表 | `depth_profile` — 实际深度 vs 目标深度 (含±1m 容差带) |
| 误差指标 | `depth_error`, `pitch`, `speed` |
| 3D 元素 | 目标深度平面 (虚线) |

---

## 如何添加/修改自定义图表

### 步骤 1: 声明图表名称

```python
class MyTaskVisualizer(TaskVisualizer):
    def get_custom_plot_names(self) -> List[str]:
        return ['my_custom_chart', 'another_chart']
```

### 步骤 2: 实现绘图方法

```python
def plot_custom_figure(
    self,
    name: str,
    data: Dict[str, Any],
    save_path: Optional[str] = None
) -> 'plt.Figure':
    """绘制任务特有的图表"""
    import matplotlib.pyplot as plt

    if name == 'my_custom_chart':
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # 获取数据
        time = data.get('time', [])
        task_data = data.get('task_data', [])
        my_data = [d.get('my_metric') for d in task_data]

        # 绘制
        axes[0].plot(time, my_data, 'r-', linewidth=2)
        axes[0].set_ylabel('My Metric')
        axes[0].grid(True, alpha=0.3)

        # 更多子图...
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig

    return super().plot_custom_figure(name, data, save_path)
```

### 步骤 3: 收集数据

```python
def collect_step_data(self, env, action: np.ndarray) -> Dict[str, Any]:
    """收集每步的任务特定数据"""
    return {
        'my_metric': env.some_value,
        'another_metric': env.another_value,
    }
```

### 步骤 4: 自定义标准图表 (可选)

```python
def customize_trajectory_plot(
    self,
    ax: 'Axes3D',
    data: Dict[str, Any],
    colors: Dict[str, str]
) -> None:
    """在 3D 轨迹图中添加任务特定元素"""
    my_target = data.get('my_target')
    if my_target is not None:
        ax.scatter(*my_target, c='red', s=200, marker='*', label='My Target')

def customize_error_plot(
    self,
    axes: List['Axes'],
    data: Dict[str, Any]
) -> None:
    """自定义误差图表标签"""
    if len(axes) >= 1:
        axes[0].set_ylabel('My Custom Error')
```

---

## 可用数据字段

`data` 字典 (由 `DataHistory.to_arrays()` 返回) 包含：

```python
{
    # 时序数据
    'time': np.ndarray,              # 时间步 (N,)
    'position': np.ndarray,          # 位置 (N, 3)
    'velocity': np.ndarray,          # 速度 (N, 3)
    'attitude': np.ndarray,          # 姿态 (N, 3)
    'action': np.ndarray,            # 动作 (N, action_dim)
    'actuators': np.ndarray,         # 执行器 (N, 3)
    'errors': np.ndarray,            # 误差 (N, 3)
    'cumulative_reward': np.ndarray, # 累积奖励 (N,)
    
    # 任务相关
    'task_name': str,                # 任务名称
    'task_data': List[Dict],         # 任务特定数据 (N,)
    'reference_path': object,        # 参考路径
    'path_waypoints': np.ndarray,    # 航点
    
    # 环境信息
    'terrain': Terrain,              # 地形对象
    'obstacles': List[Obstacle],     # 障碍物列表
    'bounds': BoundsConfig,          # 边界配置
}
```

---

## MatplotlibRenderer

轻量级 2D/3D 静态分析和渲染。

```python
from gym_ocean.visualization import AUVVisualizer

viz = AUVVisualizer()

# 绘制初始状态
fig = viz.plot_initial_state(env, figsize=(16, 12))

# 运行 rollout
obs, info = env.reset()
for step in range(100):
    action = policy(obs)
    obs, reward, done, truncated, info = env.step(action)
    viz.update(env, action)  # 收集数据

    if done or truncated:
        break

# 绘制结果分析
figures = viz.plot_rollout_results(
    save_dir='./output',
    show=False,
    termination_reason=info.get('termination', {}).get('reason'),
    is_success=info.get('episode', {}).get('success', False)
)
```

---

## PyVistaRenderer

高质量 3D 实时渲染，使用 TaskVisualizer 插件系统。

```python
env = PathFollowingEnv(render_mode='pyvista')
obs, info = env.reset()

for step in range(100):
    action = policy(obs)
    obs, reward, done, truncated, info = env.step(action)
    env.render()  # 更新 3D 场景

    if done or truncated:
        break
```

### 视频录制

```python
# 方式 1: 使用 render_mode='rgb_array' + imageio
env = PathFollowingEnv(render_mode='rgb_array')
frames = []
for step in range(100):
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()
    frames.append(frame)

import imageio
imageio.mimsave('output.mp4', frames, fps=30)

# 方式 2: 使用 PyVista 内置录制
env = PathFollowingEnv(render_mode='pyvista', video_path='output.mp4')
obs, info = env.reset()
for step in range(100):
    obs, reward, done, truncated, info = env.step(action)
    # 自动录制
env.close()  # 自动保存视频
```

---

## 渲染模式

| 模式 | 说明 | 输出 |
|------|------|------|
| `None` | 不渲染 | - |
| `'human'` | 交互式 3D 窗口 | PyVista 交互窗口 |
| `'rgb_array'` | 图像数组 | `np.ndarray (H, W, 3)` |
| `'pyvista'` | 3D 实时渲染 | PyVista 窗口或截图 |

> [!NOTE]
> `AUVVisualizer` 是独立的静态分析工具，不需要设置 `render_mode`。

---

## DataHistory

Episode 数据容器，用于收集和分析 rollout 数据。

```python
from gym_ocean.visualization import DataHistory

history = DataHistory(maxlen=10000)

# 在 rollout 中更新
for step in range(100):
    obs, reward, done, truncated, info = env.step(action)
    history.update(env, action)

# 转换为数组
data = history.to_arrays()
```

---

## 示例

### 交互式查看

```python
import gymnasium as gym

env = gym.make('Ocean-PathFollowing-v0', render_mode='human')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        break

env.close()
```

### 静态分析

```python
from gym_ocean.visualization import AUVVisualizer
from gym_ocean.config import Config

config = Config.from_yaml('path_following/default')
env = PathFollowingEnv(env_config=config)

viz = AUVVisualizer()

# 绘制初始状态
fig = viz.plot_initial_state(env, figsize=(16, 12))
fig.savefig('initial_state.png')

# 运行分析
obs, info = env.reset()
for step in range(100):
    action = np.zeros(env.action_space.shape)
    obs, reward, done, truncated, info = env.step(action)
    viz.update(env, action)

# 生成分析图表
figures = viz.plot_rollout_results(save_dir='./analysis')
```

### 自定义任务图表

```python
from gym_ocean.visualization.tasks import TaskVisualizer, register

@register('my_custom_task')
class MyTaskVisualizer(TaskVisualizer):
    @property
    def task_name(self) -> str:
        return 'my_custom_task'

    def get_custom_plot_names(self) -> List[str]:
        return ['efficiency_map']

    def plot_custom_figure(self, name, data, save_path=None):
        if name == 'efficiency_map':
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 8))

            # 绘制效率热图
            time = data.get('time', [])
            efficiency = [d.get('efficiency') for d in data.get('task_data', [])]
            ax.plot(time, efficiency, 'b-', linewidth=2)
            ax.set_ylabel('Efficiency')
            ax.grid(True)

            if save_path:
                fig.savefig(save_path, dpi=150, bbox_inches='tight')

            return fig

        return super().plot_custom_figure(name, data, save_path)
```

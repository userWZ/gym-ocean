# Matplotlib 静态可视化系统

> 创建日期: 2025-12-09
> 状态: 已完成

## 概述

`matplotlib_renderer.py` 提供静态可视化功能，用于：
1. **环境初始状态** - `plot_initial_state()`
2. **Episode 结果分析** - `plot_rollout_results()`

实时 3D 渲染请使用 `PyVistaRenderer`。

## 文件位置

```
gym_ocean/visualization/renderers/matplotlib_renderer.py
```

## 核心类

### AUVVisualizer

```python
from gym_ocean.visualization import AUVVisualizer

viz = AUVVisualizer()
```

#### 主要方法

| 方法 | 功能 |
|-----|------|
| `plot_initial_state(env, save_path)` | 环境初始化可视化 |
| `plot_rollout_results(save_dir)` | Episode 结果分析（5张图） |
| `update(env, action)` | 记录每步数据 |
| `reset()` | 重置数据历史 |
| `close()` | 关闭所有图形 |

## 使用示例

### 1. 环境初始状态

```python
from gym_ocean.visualization import AUVVisualizer
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.world import WorldConfig

env = PathFollowingEnv(
    world=WorldConfig.create(terrain='complex', ocean='moderate'),
    render_mode=None
)
env.reset(seed=42)

viz = AUVVisualizer()
viz.plot_initial_state(env, save_path='initial_state.png')
```

### 2. Episode 结果分析

```python
viz = AUVVisualizer()

for step in range(max_steps):
    action = agent.get_action(obs)
    obs, reward, done, _, info = env.step(action)
    viz.update(env, action)  # 记录每步数据
    if done:
        break

# 生成 5 张分析图
viz.plot_rollout_results(save_dir='./results')
```

### 3. 便捷函数

```python
from gym_ocean.visualization import plot_environment

# 快速可视化
plot_environment(env, save_path='quick_view.png')
```

## 可视化内容

### plot_initial_state() 输出

四面板布局：

```
┌─────────────────┬─────────────────┐
│   3D View       │   Top View      │
│   (环境俯视)     │   (XY + 洋流)   │
├─────────────────┼─────────────────┤
│   Side View     │   Info Panel    │
│   (XZ 剖面)     │   (配置信息)     │
└─────────────────┴─────────────────┘
```

#### 3D View 渲染内容

| 元素 | 描述 | 颜色 |
|-----|------|------|
| 地形 | 海底表面 | 棕色渐变 |
| 水面 | z=0 平面 | 半透明蓝色 |
| AUV | 鱼雷形状 3D 模型 | 亮橙色 `#FF8C00` |
| 路径 | 虚线 + 航点 | 绿色 |
| 障碍物 | 球体 + 线框 | 紫色 |

#### Top View 渲染内容

| 元素 | 描述 |
|-----|------|
| 深度等高线 | 填充等高线图 |
| 洋流流线 | streamplot，颜色表示流速 |
| 涡旋标记 | 橙色圈=CCW，蓝色圈=CW |
| 路径 | 2D 投影 |
| 任务元素 | 目标、对接站、传感器等 |

### plot_rollout_results() 输出

5 张分析图：

| 文件名 | 内容 |
|-------|------|
| `trajectory_3d.png` | 3D 轨迹对比（参考 vs 实际） |
| `state_history.png` | 位置、速度、姿态时间曲线 |
| `control_history.png` | 控制输入时间曲线 |
| `error_history.png` | 跟踪误差时间曲线 |
| `summary.png` | 性能汇总（奖励、速度、误差分布） |

## 任务特定元素

### Hover 任务
- 橙色星形标记 `★` - 目标位置
- 虚线球体 - 容差范围

### Docking 任务
- 深红色圆柱 - 对接站 3D 模型
- 黄色信标灯 - 4 个方位灯
- 绿色虚线 - 进近走廊

### DataCollection 任务
- 青色圆点 - 传感器节点
- 金色星形 - 当前目标节点

### TrajectoryTracking 任务
- 紫色虚线 - 参考轨迹
- 绿色/红色标记 - 起点/终点

## 3D 模型

位置: `gym_ocean/visualization/resources/models/`

| 模型 | 文件 | 描述 |
|-----|------|------|
| AUV | `auv.obj` | 鱼雷形状，~4m 长 |
| 对接站 | `docking_station.obj` | 圆柱形，带对接口 |

### OBJ 加载

```python
from gym_ocean.visualization.renderers.matplotlib_renderer import load_obj, transform_model

vertices, faces = load_obj('path/to/model.obj')
transformed = transform_model(vertices, position, attitude, scale=1.0)
```

## 洋流可视化

### 流线图

使用 `matplotlib.streamplot` 显示流场：
- 颜色映射: `coolwarm` (蓝=低速, 红=高速)
- 自动显示涡旋旋转模式

### 涡旋标记

| 颜色 | 含义 |
|-----|------|
| 橙色 `#FF4500` | 逆时针涡旋 (CCW, warm eddy) |
| 蓝色 `#1E90FF` | 顺时针涡旋 (CW, cold eddy) |

标注信息：涡旋中心 + 半径

## 配置

### VisualizationConfig

```python
@dataclass
class VisualizationConfig:
    colors: Dict[str, str]  # 颜色方案
    figure_size: Tuple[int, int] = (14, 10)
```

默认颜色：

| 键 | 颜色 | 用途 |
|---|------|------|
| `vehicle` | `#FF8C00` | AUV |
| `path` | `#22c55e` | 路径 |
| `obstacle` | `#9333ea` | 障碍物 |
| `target` | `#ef4444` | 目标 |
| `water_surface` | `#60a5fa` | 水面 |
| `seafloor` | `#78716c` | 海底 |

## 与 PyVista 渲染器对比

| 特性 | Matplotlib | PyVista |
|-----|-----------|---------|
| 用途 | 静态分析图 | 实时 3D 渲染 |
| 调用方式 | `viz.plot_*()` | `env.render()` |
| 交互性 | 无 | 有（旋转、缩放） |
| 输出 | PNG 文件 | 窗口/视频 |
| 性能 | 较慢 | 较快 |

## 示例输出

### 环境初始状态
![Initial State](../../examples/output/current_full_coverage.png)

### Rollout 结果
```
results/
├── trajectory_3d.png
├── state_history.png
├── control_history.png
├── error_history.png
└── summary.png
```

## API 参考

### plot_initial_state

```python
def plot_initial_state(
    self, 
    env, 
    save_path: Optional[str] = None,
    show: bool = False
) -> plt.Figure
```

### plot_rollout_results

```python
def plot_rollout_results(
    self,
    save_dir: str = './results',
    show: bool = False
) -> None
```

### update

```python
def update(self, env, action: np.ndarray = None) -> None
```

## 依赖

- `matplotlib >= 3.5`
- `numpy`
- `mpl_toolkits.mplot3d`

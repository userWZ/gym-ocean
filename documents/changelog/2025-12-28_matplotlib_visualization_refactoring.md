# Matplotlib 可视化模块插件化重构

**日期**: 2025-12-28

## 概述

对 `gym_ocean/visualization` 模块进行了重大架构重构，引入了**任务特定可视化器插件系统**。此次重构将原本硬编码在 `matplotlib_renderer.py` 中的任务特定可视化逻辑抽取到独立的插件模块中，提高了代码的可维护性和可扩展性。

## 改进目标

1. **消除代码重复**: 不同任务环境共享相同的基础可视化逻辑
2. **符合开闭原则**: 新增任务类型无需修改核心渲染器代码
3. **提高可测试性**: 每个任务可视化器可独立测试
4. **改善代码组织**: 任务特定逻辑与通用渲染逻辑分离

## 架构变更

### 新增模块

```
gym_ocean/visualization/
├── __init__.py               # 更新导出
├── config.py                 # [NEW] 配置和数据历史
├── tasks/                    # [NEW] 任务可视化器目录
│   ├── __init__.py           # 注册表和工厂函数
│   ├── base.py               # 抽象基类 TaskVisualizer
│   ├── path_following.py     # 路径跟踪可视化器
│   ├── terrain_following.py  # 地形跟踪可视化器
│   ├── trajectory_tracking.py# 轨迹跟踪可视化器
│   ├── hover.py              # 悬停任务可视化器
│   ├── docking.py            # 对接任务可视化器
│   └── data_collection.py    # 数据采集可视化器
└── renderers/
    └── matplotlib_renderer.py # 重构后的渲染器
```

### 核心组件

#### 1. TaskVisualizer 抽象基类

定义任务可视化器的标准接口：

| 方法 | 用途 |
|------|------|
| `task_name` | 返回任务名称（用于注册） |
| `draw_3d_elements()` | 在 3D 视图绘制任务元素 |
| `draw_2d_elements()` | 在 2D 视图绘制任务元素 |
| `get_info_lines()` | 返回信息面板文本 |
| `collect_step_data()` | 收集每步的任务特定数据 |
| `get_error_data()` | 获取误差数据 |
| `get_error_labels()` | 返回误差标签 |
| `get_custom_plot_names()` | 任务特有图表名称 |
| `plot_custom_figure()` | 绘制任务特有图表 |
| `customize_trajectory_plot()` | 自定义轨迹图 |
| `customize_error_plot()` | 自定义误差图 |
| `get_summary_stats()` | 计算汇总统计 |

#### 2. 注册装饰器

使用装饰器模式注册任务可视化器：

```python
from gym_ocean.visualization.tasks import register, TaskVisualizer

@register('custom_task')
class CustomTaskVisualizer(TaskVisualizer):
    @property
    def task_name(self) -> str:
        return 'custom_task'
    
    def draw_3d_elements(self, ax, env, colors):
        # 绘制任务特定元素
        pass
```

#### 3. VisualizationConfig 和 DataHistory

将配置和数据存储逻辑从渲染器中分离：

- `VisualizationConfig`: 颜色、图表尺寸等配置
- `DataHistory`: Episode 数据收集与存储

### AUVVisualizer 重构

核心渲染器现在通过插件机制委托任务特定绘制：

```python
def _draw_3d_view(self, ax, env):
    # 1. 通用元素：地形、水面、障碍物
    self._draw_terrain_3d(ax, env.terrain, bounds)
    self._draw_water_surface(ax, bounds)
    
    # 2. 任务特定元素（通过插件）
    task_viz = self._get_task_visualizer(env)
    if task_viz:
        task_viz.draw_3d_elements(ax, env, colors)
    
    # 3. 车辆
    self._draw_auv_model(ax, env.vehicle, colors['vehicle'])
```

## 已实现的任务可视化器

| 可视化器 | 任务 | 特性 |
|----------|------|------|
| `PathFollowingVisualizer` | path_following | 路径曲线、航点、跟踪误差 |
| `TerrainFollowingVisualizer` | terrain_following | 地形轮廓、离地高度图表 |
| `TrajectoryTrackingVisualizer` | trajectory_tracking | 时间参数化轨迹 |
| `HoverVisualizer` | hover | 目标点、悬停误差 |
| `DockingVisualizer` | docking | 对接站、接近通道 |
| `DataCollectionVisualizer` | data_collection | 传感器目标点、覆盖率 |

## 使用示例

```python
from gym_ocean.visualization import AUVVisualizer

viz = AUVVisualizer()

# 初始状态可视化
env.reset()
viz.plot_initial_state(env, save_path='initial.png')

# Episode 数据收集
for step in range(max_steps):
    obs, reward, done, _, info = env.step(action)
    viz.update(env, action)
    if done:
        break

# Rollout 结果分析
viz.plot_rollout_results(
    save_dir='./results',
    termination_reason='success',
    is_success=True
)
```

## API 变更

### 新增

- `gym_ocean.visualization.tasks.TaskVisualizer` - 任务可视化器基类
- `gym_ocean.visualization.tasks.register()` - 注册装饰器
- `gym_ocean.visualization.tasks.get_visualizer()` - 获取可视化器实例
- `gym_ocean.visualization.tasks.list_visualizers()` - 列出所有可视化器
- `gym_ocean.visualization.config.VisualizationConfig` - 配置类
- `gym_ocean.visualization.config.DataHistory` - 数据历史类

### 保持兼容

- `AUVVisualizer.plot_initial_state()` - 接口不变
- `AUVVisualizer.plot_rollout_results()` - 接口不变

## 扩展指南

添加新任务可视化器：

1. 在 `gym_ocean/visualization/tasks/` 创建新文件
2. 继承 `TaskVisualizer` 基类
3. 使用 `@register('task_name')` 装饰器
4. 在 `tasks/__init__.py` 中导入新模块

## 文件变更清单

| 文件 | 操作 | 描述 |
|------|------|------|
| `config.py` | 新增 | 配置和数据历史类 |
| `tasks/__init__.py` | 新增 | 注册表和工厂函数 |
| `tasks/base.py` | 新增 | TaskVisualizer 抽象基类 |
| `tasks/path_following.py` | 新增 | 路径跟踪可视化器 |
| `tasks/terrain_following.py` | 新增 | 地形跟踪可视化器 |
| `tasks/trajectory_tracking.py` | 新增 | 轨迹跟踪可视化器 |
| `tasks/hover.py` | 新增 | 悬停任务可视化器 |
| `tasks/docking.py` | 新增 | 对接任务可视化器 |
| `tasks/data_collection.py` | 新增 | 数据采集可视化器 |
| `matplotlib_renderer.py` | 重构 | 使用插件架构 |
| `__init__.py` | 更新 | 导出新组件 |

## 测试验证

运行 task demos 验证可视化功能：

```bash
# 测试各任务可视化
python examples/02_task_demos/01_path_following_demo.py
python examples/02_task_demos/03_terrain_following_demo.py
python examples/02_task_demos/02_hover_demo.py
```

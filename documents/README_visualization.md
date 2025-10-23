# 可视化系统重构说明

## 重构目标

将原本分散在多个文件中的可视化功能重新整合到一个统一的可视化系统中，提高代码的可维护性和可重用性。

## 新的架构

### 1. 模块化设计

可视化系统现在分为四个主要类：

- **EnvironmentVisualizer**: 负责3D环境可视化
- **SimulationVisualizer**: 负责仿真数据时间序列可视化
- **AnalysisVisualizer**: 负责分析图表和性能指标可视化
- **UnifiedVisualizer**: 提供统一的可视化接口

### 2. 职责分离

- **环境类** (`PathColav3d`): 专注于环境逻辑，移除了可视化方法
- **工具类** (`utils.py`): 提供便捷的可视化函数
- **可视化模块** (`visualization.py`): 集中管理所有可视化功能

## 使用方法

### 基本使用

```python
from gym_auv.utils.visualization import UnifiedVisualizer

# 创建可视化实例
visualizer = UnifiedVisualizer()

# 绘制完整的仿真分析
axes = visualizer.plot_complete_simulation_analysis(env, sim_df)

# 绘制多次仿真对比
axes = visualizer.plot_multi_simulation_comparison(
    env, [sim_df1, sim_df2], 
    labels=["Method 1", "Method 2"]
)
```

### 分类使用

```python
# 环境可视化
visualizer.env_viz.plot_3d_trajectory(env.path, env.obstacles, sim_df)
visualizer.env_viz.plot_multiple_3d_trajectories(env.path, env.obstacles, sim_dfs)

# 仿真数据可视化
visualizer.sim_viz.plot_attitude(sim_df)
visualizer.sim_viz.plot_velocity(sim_df)
visualizer.sim_viz.plot_control_inputs(sim_dfs, labels)

# 分析可视化
visualizer.analysis_viz.plot_collision_reward_function()
visualizer.analysis_viz.calculate_and_plot_IAE(sim_dfs, labels)
```

### 便捷函数使用

```python
from utils import plot_3d, plot_attitude, plot_velocity

# 保持原有的使用方式
plot_3d(env, sim_df)
plot_attitude(sim_df)
plot_velocity(sim_df)
```

## 主要改进

### 1. 代码整合
- 移除了重复的可视化代码
- 统一了绘图样式和配置
- 减少了代码维护负担

### 2. 功能增强
- 新增了批量仿真分析功能
- 改进了多轨迹对比功能
- 增强了性能指标可视化

### 3. 接口优化
- 提供了统一的可视化接口
- 保持了向后兼容性
- 简化了使用流程

### 4. 架构改进
- 清晰的职责分离
- 模块化的设计
- 易于扩展和维护

## 迁移指南

### 从环境类调用改为直接调用

**旧方式:**
```python
ax = env.unwrapped.plot3D()
```

**新方式:**
```python
from gym_auv.utils.visualization import plot_3d_environment
ax = plot_3d_environment(env.path, env.obstacles)
```

### 从utils函数改为新的可视化系统

**旧方式:**
```python
plot_3d(env, sim_df)
```

**新方式:**
```python
# 依然可以使用，但现在内部使用新的可视化系统
plot_3d(env, sim_df)

# 或者直接使用新的接口
visualizer = UnifiedVisualizer()
visualizer.env_viz.plot_3d_trajectory(env.path, env.obstacles, sim_df)
```

## 扩展指南

### 添加新的可视化功能

1. **环境可视化**: 在`EnvironmentVisualizer`类中添加静态方法
2. **仿真数据可视化**: 在`SimulationVisualizer`类中添加静态方法
3. **分析可视化**: 在`AnalysisVisualizer`类中添加静态方法
4. **统一接口**: 在`UnifiedVisualizer`类中添加组合方法

### 自定义可视化样式

```python
class CustomVisualizer(UnifiedVisualizer):
    def __init__(self):
        super().__init__()
        # 自定义样式配置
        self.custom_colors = ['#FF0000', '#00FF00', '#0000FF']
    
    def plot_custom_analysis(self, data):
        # 自定义分析图表
        pass
```

## 注意事项

1. **向后兼容**: 原有的便捷函数仍然可用
2. **性能**: 新系统避免了重复的图形对象创建
3. **内存**: 合理使用`show_plots=False`参数来避免内存泄漏
4. **扩展性**: 遵循现有的设计模式添加新功能 
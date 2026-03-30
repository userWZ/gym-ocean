"""
Gym-Ocean Visualization Module.

提供 gym-ocean 环境的可视化功能：
- AUVVisualizer: Matplotlib 静态渲染器
- PyVistaRenderer: PyVista 3D 渲染器
- TaskVisualizer: 任务特定可视化插件基类

Usage:
    from gym_ocean.visualization import AUVVisualizer, PyVistaRenderer
    
    # 或通过环境使用
    env = PathFollowingEnv(render_mode='pyvista')
    env.render()
"""

# 配置
from .config import VisualizationConfig, DataHistory

# Matplotlib 渲染器与帧录制器
from .renderers import (
    AUVVisualizer,
    FrameRecorder,
    plot_environment,
    create_visualizer,
    HAS_PYVISTA,
)

# 任务可视化器
from .tasks import (
    TaskVisualizer,
    get_visualizer,
    list_visualizers,
)

# PyVista 渲染器 (可选)
try:
    from .renderers import PyVistaRenderer
except ImportError:
    PyVistaRenderer = None

__all__ = [
    # 配置
    'VisualizationConfig',
    'DataHistory',
    
    # Matplotlib 渲染器与组件
    'AUVVisualizer',
    'FrameRecorder',
    'plot_environment',
    'create_visualizer',
    
    # PyVista 渲染器
    'PyVistaRenderer',
    'HAS_PYVISTA',
    
    # 任务可视化器
    'TaskVisualizer',
    'get_visualizer',
    'list_visualizers',
]

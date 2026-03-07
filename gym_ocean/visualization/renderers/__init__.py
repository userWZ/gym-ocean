"""
Renderers for AUV environments.

- AUVVisualizer: Static visualization (matplotlib) for initial state and post-episode analysis
- PyVistaRenderer: Real-time 3D rendering (PyVista) for env.render()
"""

# 配置类
from ..config import VisualizationConfig, DataHistory

# Matplotlib 渲染器
from .matplotlib_renderer import (
    AUVVisualizer,
    plot_environment,
    create_visualizer,
)
from .frame_recorder import FrameRecorder

# PyVista-based 3D renderer (optional)
try:
    from .pyvista_renderer import PyVistaRenderer
    HAS_PYVISTA = True
except ImportError:
    PyVistaRenderer = None
    HAS_PYVISTA = False


__all__ = [
    # Matplotlib renderer
    'AUVVisualizer',
    'FrameRecorder',
    'VisualizationConfig',
    'DataHistory',
    'plot_environment',
    'create_visualizer',
    
    # PyVista renderer
    'PyVistaRenderer',
    'HAS_PYVISTA',
]

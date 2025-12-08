"""
Gym-Ocean Visualization Module.

Provides real-time rendering for env.render():
- AUVVisualizer: 2D Matplotlib renderer
- PyVistaRenderer: 3D PyVista renderer

Usage:
    from gym_ocean.visualization import AUVVisualizer, PyVistaRenderer
    
    # Or use via environment
    env = PathFollowingEnv(render_mode='pyvista')
    env.render()
"""

from .renderers import (
    AUVVisualizer,
    VisualizationConfig,
    DataHistory,
    plot_environment,
    create_visualizer,
    HAS_PYVISTA,
)

# PyVista renderer (optional)
try:
    from .renderers import PyVistaRenderer
except ImportError:
    PyVistaRenderer = None

__all__ = [
    # Matplotlib renderer
    'AUVVisualizer',
    'VisualizationConfig',
    'DataHistory',
    'plot_environment',
    'create_visualizer',
    
    # PyVista renderer
    'PyVistaRenderer',
    'HAS_PYVISTA',
]

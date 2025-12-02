"""
Visualization utilities for AUV simulation.

Main Classes:
    - AUVVisualizer: Unified visualization system (matplotlib-based)
        * plot_initial_state(): Visualize environment setup
        * render(): Real-time Gymnasium rendering with sonar
        * plot_rollout_results(): Post-episode analysis figures

    - Ocean3DViewer: High-quality 3D visualization (PyVista-based)
        * plot_environment(): Realistic 3D ocean environment
        * show_interactive(): Interactive 3D viewer

Usage:
    # Quick 2D/matplotlib visualization
    from gym_ocean.utils.visualization import plot_environment, AUVVisualizer
    env = gym.make('Ocean-PathFollowing-v0')
    env.reset()
    plot_environment(env)

    # High-quality 3D visualization (requires PyVista)
    from gym_ocean.utils.visualization import plot_ocean_3d
    plot_ocean_3d(env, save_path='ocean_3d.png')

    # Interactive 3D viewer
    from gym_ocean.utils.visualization import show_ocean_interactive
    show_ocean_interactive(env)
"""

# Main unified visualizer (matplotlib-based)
from .visualizer import (
    AUVVisualizer,
    VisualizationConfig,
    DataHistory,
    plot_environment,
    create_visualizer,
)

# PyVista-based 3D viewer (optional, requires pyvista)
try:
    from .ocean_3d_viewer import (
        Ocean3DViewer,
        Ocean3DConfig,
        plot_ocean_3d,
        show_ocean_interactive,
        PYVISTA_AVAILABLE,
    )
except ImportError:
    PYVISTA_AVAILABLE = False
    Ocean3DViewer = None
    Ocean3DConfig = None
    plot_ocean_3d = None
    show_ocean_interactive = None


__all__ = [
    # Main unified API (matplotlib)
    'AUVVisualizer',
    'VisualizationConfig',
    'DataHistory',
    'plot_environment',
    'create_visualizer',

    # PyVista 3D viewer
    'Ocean3DViewer',
    'Ocean3DConfig',
    'plot_ocean_3d',
    'show_ocean_interactive',
    'PYVISTA_AVAILABLE',
]

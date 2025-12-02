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

Legacy Classes (deprecated, kept for backward compatibility):
    - EnvironmentVisualizer, SimulationVisualizer, AnalysisVisualizer
    - RealtimeVisualizer, OceanAUVVisualizer
    - GymRenderer

Usage:
    # Quick 2D/matplotlib visualization
    from gym_ocean.utils.visualization import plot_environment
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

# New unified visualizer (matplotlib-based)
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

# Legacy imports (deprecated but kept for backward compatibility)
from .visualization import (
    EnvironmentVisualizer,
    SimulationVisualizer,
    AnalysisVisualizer,
    UnifiedVisualizer,
)

from .realtime_visualization import RealtimeVisualizer, PerformanceMonitor

from .ocean_visualization import (
    OceanEnvironmentVisualizer,
    AUVTrackingMonitor,
    EnergyConsumptionAnalyzer,
    MissionSummaryVisualizer,
    OceanAUVVisualizer,
)

# GymRenderer requires Tk, import separately if needed
try:
    from .gym_renderer import GymRenderer
except ImportError:
    GymRenderer = None

# Interactive visualization (optional, requires plotly)
try:
    from .interactive_visualization import (
        InteractiveEnvironmentVisualizer,
        EnhancedAnalysisVisualizer,
        InteractiveUnifiedVisualizer,
        plot_interactive_3d,
        plot_interactive_multiple_3d,
        plot_performance_analysis,
        create_full_analysis_dashboard,
    )
    INTERACTIVE_AVAILABLE = True
except ImportError:
    INTERACTIVE_AVAILABLE = False


__all__ = [
    # New unified API (matplotlib)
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

    # Legacy classes (deprecated)
    'EnvironmentVisualizer',
    'SimulationVisualizer',
    'AnalysisVisualizer',
    'UnifiedVisualizer',
    'GymRenderer',
    'RealtimeVisualizer',
    'PerformanceMonitor',
    'OceanEnvironmentVisualizer',
    'AUVTrackingMonitor',
    'EnergyConsumptionAnalyzer',
    'MissionSummaryVisualizer',
    'OceanAUVVisualizer',
    'INTERACTIVE_AVAILABLE',
]

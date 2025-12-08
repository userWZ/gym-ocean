"""
Gym-Ocean Visualization Module.

Provides comprehensive visualization support for all tasks:
- Task-specific visualizers (path following, hover, trajectory tracking, docking, area coverage)
- Reusable components (vehicle, ocean, metrics)
- Base utilities and configuration

Usage:
    from gym_ocean.visualization import get_task_visualizer, VisualizationConfig
    from gym_ocean.visualization.components import VehicleRenderer, OceanRenderer

    # Get task-specific visualizer
    viz = get_task_visualizer('path_following')
    viz.draw_3d(ax, env)

    # Use components
    vehicle_renderer = VehicleRenderer()
    vehicle_renderer.draw_top_view(ax, position, attitude)
"""

from .base import (
    VisualizationConfig,
    draw_sphere,
    draw_circle_2d,
    draw_arrow_2d,
    draw_bounds_2d,
    draw_progress_bar,
    get_bounds_from_path,
    normalize_angle,
    get_heatmap_color,
    blend_colors,
)

from .tasks import (
    TaskVisualizer,
    PathFollowingVisualizer,
    HoverVisualizer,
    TrajectoryTrackingVisualizer,
    DockingVisualizer,
    AreaCoverageVisualizer,
    TASK_VISUALIZERS,
    get_task_visualizer,
    register_task_visualizer,
    list_task_visualizers,
)

from .components import (
    VehicleRenderer,
    OceanRenderer,
    MetricsPanel,
)

__all__ = [
    # Configuration
    'VisualizationConfig',

    # Base utilities
    'draw_sphere',
    'draw_circle_2d',
    'draw_arrow_2d',
    'draw_bounds_2d',
    'draw_progress_bar',
    'get_bounds_from_path',
    'normalize_angle',
    'get_heatmap_color',
    'blend_colors',

    # Task visualizers
    'TaskVisualizer',
    'PathFollowingVisualizer',
    'HoverVisualizer',
    'TrajectoryTrackingVisualizer',
    'DockingVisualizer',
    'AreaCoverageVisualizer',
    'TASK_VISUALIZERS',
    'get_task_visualizer',
    'register_task_visualizer',
    'list_task_visualizers',

    # Components
    'VehicleRenderer',
    'OceanRenderer',
    'MetricsPanel',
]

"""
Task-specific visualization modules.

Each task has its own visualizer that implements the TaskVisualizer interface.
"""

from typing import Dict, Type, Optional

from .base import TaskVisualizer
from .path_following import PathFollowingVisualizer
from .hover import HoverVisualizer
from .trajectory_tracking import TrajectoryTrackingVisualizer
from .docking import DockingVisualizer
from .area_coverage import AreaCoverageVisualizer


# Task visualizer registry
TASK_VISUALIZERS: Dict[str, Type[TaskVisualizer]] = {
    'path_following': PathFollowingVisualizer,
    'hover': HoverVisualizer,
    'trajectory_tracking': TrajectoryTrackingVisualizer,
    'docking': DockingVisualizer,
    'area_coverage': AreaCoverageVisualizer,
}


def get_task_visualizer(
    task_name: str,
    config: Optional[Dict] = None
) -> TaskVisualizer:
    """
    Get a task visualizer by name.

    Args:
        task_name: Name of the task ('path_following', 'hover', etc.)
        config: Optional configuration dictionary

    Returns:
        TaskVisualizer instance

    Raises:
        ValueError: If task name is not found

    Example:
        viz = get_task_visualizer('hover')
        viz.draw_3d(ax, env)
    """
    if task_name not in TASK_VISUALIZERS:
        available = list(TASK_VISUALIZERS.keys())
        raise ValueError(f"Unknown task: {task_name}. Available: {available}")

    return TASK_VISUALIZERS[task_name](config)


def register_task_visualizer(
    task_name: str,
    visualizer_class: Type[TaskVisualizer]
) -> None:
    """
    Register a custom task visualizer.

    Args:
        task_name: Name to register under
        visualizer_class: Visualizer class (must inherit from TaskVisualizer)

    Example:
        class MyCustomVisualizer(TaskVisualizer):
            task_name = 'my_task'
            ...

        register_task_visualizer('my_task', MyCustomVisualizer)
    """
    if not issubclass(visualizer_class, TaskVisualizer):
        raise TypeError(
            f"visualizer_class must inherit from TaskVisualizer, "
            f"got {type(visualizer_class)}"
        )
    TASK_VISUALIZERS[task_name] = visualizer_class


def list_task_visualizers() -> list:
    """List all available task visualizer names."""
    return list(TASK_VISUALIZERS.keys())


__all__ = [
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
]

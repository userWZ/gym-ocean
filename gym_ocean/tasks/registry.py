"""
Task Registry.

Provides task registration and factory functions.
"""

from typing import Dict, Type

from .base import PrimaryTask
from .path_following.task import PathFollowingPrimaryTask
from .hover.task import HoverPrimaryTask
from .trajectory_tracking.task import TrajectoryTrackingPrimaryTask
from .docking.task import DockingPrimaryTask
from .area_coverage.task import AreaCoveragePrimaryTask


# Task registry
PRIMARY_TASKS: Dict[str, Type[PrimaryTask]] = {
    'path_following': PathFollowingPrimaryTask,
    'hover': HoverPrimaryTask,
    'trajectory_tracking': TrajectoryTrackingPrimaryTask,
    'docking': DockingPrimaryTask,
    'area_coverage': AreaCoveragePrimaryTask,
}


def get_primary_task(name: str, config: dict = None) -> PrimaryTask:
    """
    Get a primary task by name.

    Args:
        name: Task name ('path_following', 'hover', 'trajectory_tracking', 'docking', 'area_coverage')
        config: Task configuration

    Returns:
        PrimaryTask instance

    Raises:
        ValueError: If task name is not found

    Example:
        task = get_primary_task('path_following', {'max_cross_track_error': 15.0})
    """
    if name not in PRIMARY_TASKS:
        available = list(PRIMARY_TASKS.keys())
        raise ValueError(f"Unknown task: {name}. Available: {available}")

    return PRIMARY_TASKS[name](config)


def register_task(name: str, task_class: Type[PrimaryTask]) -> None:
    """
    Register a custom task.

    Args:
        name: Task name
        task_class: Task class (must inherit from PrimaryTask)

    Example:
        class MyCustomTask(PrimaryTask):
            name = 'my_task'
            ...

        register_task('my_task', MyCustomTask)
    """
    if not issubclass(task_class, PrimaryTask):
        raise TypeError(f"task_class must inherit from PrimaryTask, got {type(task_class)}")
    PRIMARY_TASKS[name] = task_class


def list_tasks() -> list:
    """
    List all available task names.

    Returns:
        List of task names
    """
    return list(PRIMARY_TASKS.keys())

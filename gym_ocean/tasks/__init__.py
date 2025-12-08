"""
Tasks module for gym-ocean.

This module provides primary task definitions that specify
objectives and termination conditions for the AUV environment.

Available Tasks:
    - path_following: Follow a geometric path to goal
    - hover: Station-keeping at a target position
    - trajectory_tracking: Follow time-parameterized trajectory
    - docking: Approach and dock with target
    - area_coverage: Complete coverage of designated area

Example:
    from gym_ocean.core.tasks import get_primary_task, PathFollowingPrimaryTask

    # Using factory function
    task = get_primary_task('path_following', config={'max_cross_track_error': 15.0})

    # Direct instantiation
    task = PathFollowingPrimaryTask(config={'max_cross_track_error': 15.0})

    # Custom task
    from gym_ocean.core.tasks import PrimaryTask, register_task

    class MyTask(PrimaryTask):
        name = 'my_task'
        def is_success(self, state): ...
        def is_failure(self, state): ...

    register_task('my_task', MyTask)
"""

from .base import PrimaryTask, TaskStatus
from .path_following.task import PathFollowingPrimaryTask
from .hover.task import HoverPrimaryTask
from .trajectory_tracking.task import TrajectoryTrackingPrimaryTask
from .docking.task import DockingPrimaryTask
from .area_coverage.task import AreaCoveragePrimaryTask
from .area_coverage.coverage_map import CoverageMap, CoverageMapConfig
from .registry import (
    PRIMARY_TASKS,
    get_primary_task,
    register_task,
    list_tasks,
)

__all__ = [
    # Base classes
    'PrimaryTask',
    'TaskStatus',
    # Concrete tasks
    'PathFollowingPrimaryTask',
    'HoverPrimaryTask',
    'TrajectoryTrackingPrimaryTask',
    'DockingPrimaryTask',
    'AreaCoveragePrimaryTask',
    'CoverageMap',
    'CoverageMapConfig',
    # Registry
    'PRIMARY_TASKS',
    'get_primary_task',
    'register_task',
    'list_tasks',
]

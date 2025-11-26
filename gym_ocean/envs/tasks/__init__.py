"""
Task implementations for ocean navigation environments.

Different task types using the Strategy pattern.
"""

from .path_following import PathFollowingTask
from .obstacle_avoidance import ObstacleAvoidanceTask
from .energy_efficiency import EnergyEfficiencyTask
from .trajectory_tracking import TrajectoryTrackingTask

__all__ = [
    'PathFollowingTask',
    'ObstacleAvoidanceTask',
    'EnergyEfficiencyTask',
    'TrajectoryTrackingTask',
]


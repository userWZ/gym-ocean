"""
Task implementations for ocean navigation environments.

Different task types using the Strategy pattern.
"""

from .path_following import PathFollowingTask
from .obstacle_avoidance import ObstacleAvoidanceTask
from .energy_efficiency import EnergyEfficiencyTask

__all__ = [
    'PathFollowingTask',
    'ObstacleAvoidanceTask',
    'EnergyEfficiencyTask',
]


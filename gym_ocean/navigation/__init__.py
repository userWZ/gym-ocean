"""
Navigation system for gym-ocean.

Provides path following, trajectory tracking, and waypoint management functionality.
"""

from .path_follower import PathFollower
from .waypoint_manager import WaypointManager
from .trajectory_tracker import TrajectoryTracker, Trajectory

__all__ = [
    'PathFollower',
    'WaypointManager',
    'TrajectoryTracker',
    'Trajectory',
]


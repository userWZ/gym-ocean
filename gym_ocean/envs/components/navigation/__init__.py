"""
Navigation components for AUV environments.

Provides path following, waypoint management, and trajectory tracking.
"""

from .path_follower import PathFollower
from .waypoint_manager import WaypointManager
from .trajectory_tracker import TrajectoryTracker, Trajectory, create_constant_velocity_trajectory

__all__ = [
    'PathFollower',
    'WaypointManager',
    'TrajectoryTracker',
    'Trajectory',
    'create_constant_velocity_trajectory',
]

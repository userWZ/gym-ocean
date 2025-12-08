"""
Trajectory Tracking components for AUV navigation.

Provides time-parameterized trajectory tracking and control.
"""

from .trajectory_tracker import TrajectoryTracker, Trajectory, create_constant_velocity_trajectory

__all__ = [
    'TrajectoryTracker',
    'Trajectory',
    'create_constant_velocity_trajectory',
]

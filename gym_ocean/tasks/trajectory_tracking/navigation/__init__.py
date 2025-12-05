"""
Trajectory Tracking components for AUV navigation.

Provides time-parameterized trajectory tracking and control.
"""

from .trajectory_tracker import TrajectoryTracker, Trajectory

__all__ = [
    'TrajectoryTracker',
    'Trajectory',
]

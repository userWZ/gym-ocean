"""
Navigation system for gym-ocean.

Submodules:
    - path_following: Path generation, interpolation, and following control
    - trajectory: Time-parameterized trajectory tracking
"""

# Path Following
from .path_following import (
    Path3D,
    PathFollower,
    WaypointManager,
    generate_waypoints,
    WaypointConfig,
    validate_waypoints,
    print_waypoints,
)

# Trajectory Tracking
from .trajectory import (
    TrajectoryTracker,
    Trajectory,
)

__all__ = [
    # Path Following
    'Path3D',
    'PathFollower',
    'WaypointManager',
    'generate_waypoints',
    'WaypointConfig',
    'validate_waypoints',
    'print_waypoints',
    # Trajectory
    'TrajectoryTracker',
    'Trajectory',
]


"""
Path Following components for AUV navigation.

Provides waypoint generation, path interpolation, and path following control.
"""

from .path_follower import PathFollower
from .waypoint_manager import WaypointManager
from .waypoint_generator import (
    generate_waypoints,
    generate_terrain_following_waypoints,
    WaypointConfig,
    validate_waypoints,
    print_waypoints,
)

__all__ = [
    'PathFollower',
    'WaypointManager',
    'generate_waypoints',
    'generate_terrain_following_waypoints',
    'WaypointConfig',
    'validate_waypoints',
    'print_waypoints',
]


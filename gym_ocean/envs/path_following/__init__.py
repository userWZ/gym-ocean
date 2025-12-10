"""
Path Following Environment Module.

Provides PathFollowingEnv and navigation components.
"""

from .env import PathFollowingEnv
from .navigation import (
    PathFollower,
    WaypointManager,
    generate_waypoints,
    WaypointConfig,
)

__all__ = [
    'PathFollowingEnv',
    'PathFollower',
    'WaypointManager',
    'generate_waypoints',
    'WaypointConfig',
]

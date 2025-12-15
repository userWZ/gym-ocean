"""
Path generation utilities.

Provides waypoint generation functions for creating paths in the environment.
"""

from .waypoint_generator import (
    generate_waypoints,
    generate_terrain_following_waypoints,
)

__all__ = [
    'generate_waypoints',
    'generate_terrain_following_waypoints',
]

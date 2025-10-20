"""
Navigation system for gym-ocean.

Provides path planning, path tracking, and waypoint management functionality.
"""

from .path_tracker import PathTracker
from .waypoint_manager import WaypointManager

__all__ = [
    'PathTracker',
    'WaypointManager',
]


"""
Core abstractions for gym-ocean environment.

This module provides the foundational abstract classes and interfaces
that define the architecture of the underwater vehicle navigation environment.
"""

from .base_env import BaseOceanEnv
from .task import Task, TaskResult
from .vehicle import Vehicle
from .physics_engine import PhysicsEngine
from .protocols import (
    PathProtocol,
    TrajectoryProtocol,
    ObstacleProtocol,
    MovingObstacleProtocol,
    CurrentModelProtocol,
    VehicleProtocol,
)

__all__ = [
    'BaseOceanEnv',
    'Task',
    'TaskResult',
    'Vehicle',
    'PhysicsEngine',
    # Protocols
    'PathProtocol',
    'TrajectoryProtocol',
    'ObstacleProtocol',
    'MovingObstacleProtocol',
    'CurrentModelProtocol',
    'VehicleProtocol',
]


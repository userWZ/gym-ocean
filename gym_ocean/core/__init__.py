"""
Core abstractions for gym-ocean environment.

This module provides the foundational abstract classes and interfaces
that define the architecture of the underwater vehicle navigation environment.
"""

from .base_env import BaseOceanEnv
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
from .reward_component import (
    RewardComponent,
    RewardComposer,
    CostComponent,
    CostComposer,
    RewardComponentConfig,
)
from .world_config import (
    WorldConfig,
    PathConfig,
    OceanConfig,
    ObstacleConfig,
    TerrainConfig,
    get_world_preset,
    WORLD_PRESETS,
)
from ..tasks import (
    PrimaryTask,
    TaskStatus,
    PathFollowingPrimaryTask,
    HoverPrimaryTask,
    TrajectoryTrackingPrimaryTask,
    DockingPrimaryTask,
    PRIMARY_TASKS,
    get_primary_task,
    register_task,
    list_tasks,
)
# WorldGenerator is internal, use WorldConfig.generate() instead

__all__ = [
    'BaseOceanEnv',
    'Vehicle',
    'PhysicsEngine',
    # Protocols
    'PathProtocol',
    'TrajectoryProtocol',
    'ObstacleProtocol',
    'MovingObstacleProtocol',
    'CurrentModelProtocol',
    'VehicleProtocol',
    # Reward components
    'RewardComponent',
    'RewardComposer',
    'CostComponent',
    'CostComposer',
    'RewardComponentConfig',
    # World config
    'WorldConfig',
    'PathConfig',
    'OceanConfig',
    'ObstacleConfig',
    'TerrainConfig',
    'get_world_preset',
    'WORLD_PRESETS',
    # Primary tasks
    'PrimaryTask',
    'TaskStatus',
    'PathFollowingPrimaryTask',
    'HoverPrimaryTask',
    'TrajectoryTrackingPrimaryTask',
    'DockingPrimaryTask',
    'PRIMARY_TASKS',
    'get_primary_task',
    'register_task',
    'list_tasks',
]


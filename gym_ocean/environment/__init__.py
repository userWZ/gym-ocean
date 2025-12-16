"""
Environment components for gym-ocean.

Includes ocean currents, waves, obstacles, and terrain.

Main ocean environment:
    from gym_ocean.environment import OceanEnvironment

    ocean = OceanEnvironment.from_preset("moderate")
    ocean.reset()
    ocean.simulate_step(dt)
    velocity = ocean.get_velocity(position, time)
"""

# Multi-scale ocean environment
from .ocean import (
    OceanEnvironment,
    OceanConfig,
    MeanCurrentConfig,
    EddyConfig,
    EddyFieldConfig,
    TurbulenceConfig,
    OCEAN_PRESETS,
    get_ocean_preset,
)

# Terrain
from .terrain import Terrain

# Obstacles
from .obstacles import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
    create_obstacles_on_path,
    create_random_obstacles,
)

# Environs Generator
from .environs_generator import EnvironsGenerator, GeneratedWorld

__all__ = [
    # Ocean environment
    'OceanEnvironment',
    'OceanConfig',
    'MeanCurrentConfig',
    'EddyConfig',
    'EddyFieldConfig',
    'TurbulenceConfig',
    'OCEAN_PRESETS',
    'get_ocean_preset',

    # Terrain
    'Terrain',

    # Obstacles
    'Obstacle',
    'MovingObstacle',
    'MovementPattern',
    'create_obstacles_on_path',
    'create_random_obstacles',

    # Environs Generator
    'EnvironsGenerator',
    'GeneratedWorld',
]

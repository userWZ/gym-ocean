"""
Environment components for gym-ocean.

Includes ocean currents and terrain.

Main ocean current:
    from gym_ocean.environment import Current

    current = Current.from_preset("moderate")
    current.reset()
    current.simulate_step(dt=0.1)
    velocity = current.get_velocity(position, time)
"""

from .current import (
    Current,
    CurrentConfig,
    MeanCurrentConfig,
    EddyConfig,
    EddyFieldConfig,
    TurbulenceConfig,
    CURRENT_PRESETS,
    get_preset,
)

from .terrain import Terrain

from .environs_generator import EnvironsGenerator, GeneratedWorld

__all__ = [
    'Current',
    'CurrentConfig',
    'MeanCurrentConfig',
    'EddyConfig',
    'EddyFieldConfig',
    'TurbulenceConfig',
    'CURRENT_PRESETS',
    'get_preset',
    'Terrain',
    'EnvironsGenerator',
    'GeneratedWorld',
]

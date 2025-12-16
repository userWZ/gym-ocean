"""
Ocean environment module.

Provides multi-scale ocean current simulation:
- Large-scale mean current with tidal variation
- Mesoscale eddy field with Rankine/Lamb-Oseen vortices
- Small-scale turbulence using Ornstein-Uhlenbeck process

Main interface:
    from gym_ocean.environment.ocean import OceanEnvironment

    # From preset
    ocean = OceanEnvironment.from_preset("moderate")

    # From difficulty level
    ocean = OceanEnvironment.from_difficulty(0.5)

    # In simulation
    ocean.reset()
    for step in range(max_steps):
        ocean.simulate_step(dt)
        velocity = ocean.get_velocity(position, time)

Presets:
    - "calm": No currents (debugging/basic training)
    - "moderate": Light currents with turbulence
    - "rough": Full environment with eddies and tidal
"""

# Main interface
from .ocean_environment import OceanEnvironment
from .generator import OceanGenerator

# Configuration
from .configs import (
    OceanConfig,
    MeanCurrentConfig,
    EddyConfig,
    EddyFieldConfig,
    TurbulenceConfig,
    OCEAN_PRESETS,
    get_ocean_preset,
)

# Components (for advanced usage)
from .components import (
    MeanCurrent,
    EddyField,
    Turbulence,
)

__all__ = [
    # Main interface
    'OceanEnvironment',

    # Configuration
    'OceanConfig',
    'MeanCurrentConfig',
    'EddyConfig',
    'EddyFieldConfig',
    'TurbulenceConfig',
    'OCEAN_PRESETS',
    'get_ocean_preset',

    # Components
    'MeanCurrent',
    'EddyField',
    'Turbulence',
    'OceanGenerator',
]

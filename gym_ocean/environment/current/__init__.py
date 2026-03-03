"""
Ocean current module.

Provides multi-scale ocean current simulation:
- Large-scale mean current with tidal variation
- Mesoscale eddy field with Rankine/Lamb-Oseen vortices
- Small-scale turbulence using Ornstein-Uhlenbeck process

Main interface:
    from gym_ocean.environment.current import Current

    current = Current.from_preset("moderate", x_bounds=(-250, 250), y_bounds=(-250, 250))
    current.reset()
    for step in range(max_steps):
        current.simulate_step(dt=0.1)
        velocity = current.get_velocity(position, time)
"""

from .current import Current, CurrentConfig
from .preset import CurrentPreset, CURRENT_PRESETS, get_preset
from .generator import EddyGenerator

from .components import (
    MeanCurrent,
    MeanCurrentConfig,
    EddyField,
    EddyConfig,
    EddyFieldConfig,
    Turbulence,
    TurbulenceConfig,
)

__all__ = [
    'Current',
    'CurrentConfig',
    'CurrentPreset',
    'EddyGenerator',
    'CURRENT_PRESETS',
    'get_preset',
    'MeanCurrent',
    'MeanCurrentConfig',
    'EddyField',
    'EddyConfig',
    'EddyFieldConfig',
    'Turbulence',
    'TurbulenceConfig',
]

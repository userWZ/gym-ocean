"""
Ocean environment configuration module.
"""

from .ocean_config import (
    MeanCurrentConfig,
    EddyConfig,
    EddyFieldConfig,
    TurbulenceConfig,
    OceanConfig,
)
from .presets import OCEAN_PRESETS, get_ocean_preset

__all__ = [
    'MeanCurrentConfig',
    'EddyConfig',
    'EddyFieldConfig',
    'TurbulenceConfig',
    'OceanConfig',
    'OCEAN_PRESETS',
    'get_ocean_preset',
]

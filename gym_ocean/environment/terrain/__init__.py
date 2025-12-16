"""
Terrain models for seafloor simulation.

This module provides:
- Terrain: Core terrain class with NED coordinate convention
- TerrainGenerator: Builder-pattern feature generator
- TerrainPresets: Ready-to-use terrain configurations
- GEBCOManager: GEBCO data loading and management
- GEBCOTerrainSampler: Task-specific terrain sampling from GEBCO data
- TASK_TERRAIN_CONFIGS: Pre-defined terrain regions for different tasks
"""

from .seafloor import Terrain
from .generator import TerrainGenerator
from .preset_generator import TerrainPresetGenerator
from .presets import TerrainPresets
from .gebco_manager import GEBCOManager
from .gebco_regions import (
    GEBCOTerrainSampler,
    TerrainRegion,
    TASK_TERRAIN_CONFIGS,
    get_terrain_for_task,
)

__all__ = [
    'Terrain',
    'TerrainGenerator',
    'TerrainPresetGenerator',
    'TerrainPresets',
    'GEBCOManager',
    'GEBCOTerrainSampler',
    'TerrainRegion',
    'TASK_TERRAIN_CONFIGS',
    'get_terrain_for_task',
]

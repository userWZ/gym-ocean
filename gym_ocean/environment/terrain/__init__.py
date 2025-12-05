"""
Terrain models for seafloor simulation.

This module provides:
- Terrain: Core terrain class with NED coordinate convention
- TerrainGenerator: Builder-pattern feature generator
- TerrainPresets: Ready-to-use terrain configurations
- GEBCOManager: GEBCO data loading and management
"""

from .seafloor import Terrain
from .generator import TerrainGenerator
from .presets import TerrainPresets
from .gebco_manager import GEBCOManager

__all__ = ['Terrain', 'TerrainGenerator', 'TerrainPresets', 'GEBCOManager']

"""
Unit tests for ocean environment components.

Tests for Terrain component.
For OceanEnvironment tests, see test_ocean_environment.py.
"""

import pytest
import numpy as np


class TestTerrain:
    """Test terrain model."""

    def test_initialization(self):
        """Test terrain initialization."""
        from gym_ocean.environment.terrain import Terrain

        # Default flat terrain
        terrain = Terrain(default_depth=50.0)

        assert terrain.default_depth == 50.0
        assert terrain.terrain_data is not None

    def test_depth_query(self):
        """Test depth at position."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain(default_depth=50.0)

        depth = terrain.get_depth_at_position(50, 50)

        assert isinstance(depth, (float, np.floating))
        assert depth > 0  # Depth should be positive

    def test_safety_check(self):
        """Test seafloor clearance check."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain(default_depth=50.0)

        # Safe position (25m deep in 50m water)
        is_safe = terrain.is_above_seafloor(50, 50, -25, margin=2.0)
        assert is_safe == True

        # Unsafe position (60m deep in 50m water)
        is_safe = terrain.is_above_seafloor(50, 50, -60, margin=2.0)
        assert is_safe == False

    def test_clearance(self):
        """Test clearance calculation."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain(default_depth=50.0)

        # At 25m depth in 50m water
        clearance = terrain.get_clearance(50, 50, -25)

        assert clearance > 0  # Should be about 25m clearance
        assert abs(clearance - 25.0) < 5.0  # Approximately 25m

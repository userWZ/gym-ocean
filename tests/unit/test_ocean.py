"""
Unit tests for ocean environment components.

Tests for Terrain component using NED coordinate system.
For OceanEnvironment tests, see test_ocean_environment.py.
"""

import pytest
import numpy as np


class TestTerrain:
    """Test terrain model with NED coordinate system."""

    def test_generate_flat(self):
        """Test flat terrain generation."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(-50, 150),
            y_bounds=(-50, 50),
            seafloor_z=-50.0,
            resolution=50
        )

        assert terrain.terrain_data is not None
        assert terrain.x_min == -50
        assert terrain.x_max == 150
        # Terrain data should be negative (NED)
        assert terrain.terrain_data.max() < 0

    def test_generate_slope(self):
        """Test sloped terrain generation."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_slope(
            x_bounds=(-50, 150),
            y_bounds=(-50, 50),
            shallow_z=-20.0,
            deep_z=-80.0,
            direction='north',
            resolution=50
        )

        assert terrain.terrain_data is not None
        # Check that there's variation in depth
        z_range = terrain.terrain_data.max() - terrain.terrain_data.min()
        assert z_range > 10  # Should have significant depth variation

    def test_seafloor_z_query(self):
        """Test seafloor z-coordinate query (NED)."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # get_seafloor_z returns negative z (NED convention)
        z = terrain.get_seafloor_z(50, 50)

        assert isinstance(z, (float, np.floating))
        assert z < 0  # Should be negative (underwater)
        assert abs(z - (-50.0)) < 5.0  # Approximately -50m

    def test_water_depth_query(self):
        """Test water depth query (positive value)."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # get_water_depth returns positive depth value
        depth = terrain.get_water_depth(50, 50)

        assert isinstance(depth, (float, np.floating))
        assert depth > 0  # Should be positive
        assert abs(depth - 50.0) < 5.0  # Approximately 50m

    def test_safety_check(self):
        """Test seafloor clearance check."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # Safe position (25m deep in 50m water, z=-25)
        is_safe = terrain.is_above_seafloor(50, 50, -25, margin=2.0)
        assert is_safe == True

        # Unsafe position (60m deep in 50m water, z=-60)
        is_safe = terrain.is_above_seafloor(50, 50, -60, margin=2.0)
        assert is_safe == False

    def test_clearance(self):
        """Test clearance calculation."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # At z=-25 (25m deep) with seafloor at z=-50
        # Clearance = z - seafloor_z = -25 - (-50) = 25m
        clearance = terrain.get_clearance(50, 50, -25)

        assert clearance > 0  # Should be above seafloor
        assert abs(clearance - 25.0) < 5.0  # Approximately 25m

    def test_safe_depth_range(self):
        """Test safe depth range calculation."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        z_max, z_min = terrain.get_safe_depth_range(50, 50, seafloor_margin=5.0, surface_margin=3.0)

        # z_max should be near surface (with margin)
        assert z_max < 0  # Below surface
        assert z_max >= -3.0  # At surface margin

        # z_min should be above seafloor (with margin)
        assert z_min > -50.0  # Above seafloor
        assert z_min <= -45.0  # At seafloor margin


class TestTerrainGenerator:
    """Test terrain generator with builder pattern."""

    def test_add_seamount(self):
        """Test seamount feature addition."""
        from gym_ocean.environment.terrain import Terrain, TerrainGenerator

        base = Terrain.generate_flat(
            x_bounds=(-100, 100),
            y_bounds=(-100, 100),
            seafloor_z=-80.0,
            resolution=100
        )

        terrain = (
            TerrainGenerator(base)
            .add_seamount(center=(0, 0), height=30, radius=40, shape='gaussian')
            .build()
        )

        # Check that center is shallower than edges
        center_z = terrain.get_seafloor_z(0, 0)
        edge_z = terrain.get_seafloor_z(80, 80)

        assert center_z > edge_z  # Center is shallower (less negative)
        assert center_z > -80.0  # Raised by seamount

    def test_add_canyon(self):
        """Test canyon feature addition."""
        from gym_ocean.environment.terrain import Terrain, TerrainGenerator

        base = Terrain.generate_flat(
            x_bounds=(-100, 100),
            y_bounds=(-100, 100),
            seafloor_z=-50.0,
            resolution=100
        )

        terrain = (
            TerrainGenerator(base)
            .add_canyon(start=(-80, 0), end=(80, 0), depth=20, width=30)
            .build()
        )

        # Check that canyon center is deeper than edges
        canyon_z = terrain.get_seafloor_z(0, 0)
        edge_z = terrain.get_seafloor_z(0, 80)

        assert canyon_z < edge_z  # Canyon is deeper (more negative)
        assert canyon_z < -50.0  # Deepened by canyon


class TestTerrainPresets:
    """Test terrain presets."""

    def test_seamount_chain(self):
        """Test seamount chain preset."""
        from gym_ocean.environment.terrain import TerrainPresets

        terrain = TerrainPresets.seamount_chain(
            x_bounds=(-150, 150),
            y_bounds=(-100, 100),
            base_z=-80.0,
            resolution=100
        )

        assert terrain.terrain_data is not None
        # Should have significant elevation variation
        z_range = terrain.terrain_data.max() - terrain.terrain_data.min()
        assert z_range > 20  # Multiple seamounts create variation

    def test_submarine_canyon(self):
        """Test submarine canyon preset."""
        from gym_ocean.environment.terrain import TerrainPresets

        terrain = TerrainPresets.submarine_canyon(
            x_bounds=(-100, 100),
            y_bounds=(-100, 100),
            base_z=-60.0,
            resolution=100
        )

        assert terrain.terrain_data is not None
        # Should have significant depth variation
        z_range = terrain.terrain_data.max() - terrain.terrain_data.min()
        assert z_range > 15  # Canyon creates depth variation


class TestPathValidation:
    """Test terrain-aware path validation."""

    def test_is_path_valid(self):
        """Test path validation against terrain."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # Valid path (well above seafloor)
        valid_waypoints = np.array([
            [10, 10, -20],
            [50, 50, -25],
            [90, 90, -20]
        ])
        is_valid, violations = terrain.is_path_valid(
            valid_waypoints, seafloor_margin=5.0, surface_margin=3.0
        )
        assert is_valid == True
        assert violations is None

        # Invalid path (too deep)
        invalid_waypoints = np.array([
            [10, 10, -20],
            [50, 50, -55],  # Below seafloor!
            [90, 90, -20]
        ])
        is_valid, violations = terrain.is_path_valid(
            invalid_waypoints, seafloor_margin=5.0, surface_margin=3.0
        )
        assert is_valid == False
        assert violations is not None

    def test_constrain_waypoints(self):
        """Test waypoint constraining to safe depths."""
        from gym_ocean.environment.terrain import Terrain

        terrain = Terrain.generate_flat(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            seafloor_z=-50.0,
            resolution=50
        )

        # Waypoints with some out of bounds
        waypoints = np.array([
            [10, 10, -20],  # OK
            [50, 50, -55],  # Too deep
            [90, 90, 5]     # Above surface
        ])

        constrained = terrain.constrain_waypoints(
            waypoints, seafloor_margin=5.0, surface_margin=3.0
        )

        # All points should now be in valid range
        assert constrained[0, 2] == -20  # Unchanged
        assert constrained[1, 2] >= -45  # Raised from seafloor
        assert constrained[2, 2] <= -3   # Lowered below surface

"""
GEBCO data manager for loading and handling real-world bathymetry.

This module provides utilities for:
- Loading GEBCO NetCDF files
- Creating ocean/land masks
- Interpolating depth data
- Validating positions against terrain

Usage:
    from gym_ocean.environment.terrain.gebco_manager import GEBCOManager

    # Load data
    gebco = GEBCOManager('GEBCO_2024.nc')

    # Get depth
    depth = gebco.get_depth(lat=25.0, lon=122.0)

    # Check collision
    collision = gebco.check_collision(x, y, z)
"""

import numpy as np
import netCDF4 as nc
from typing import Tuple, Optional, Dict, Any
from scipy.interpolate import RegularGridInterpolator


class GEBCOManager:
    """
    Manager for GEBCO bathymetry data with ocean/land masking.

    Uses NED coordinate system for consistency with AUV.
    """

    def __init__(self, filepath: str, lon_bounds: Tuple[float, float],
                 lat_bounds: Tuple[float, float], resolution: int = 200):
        """
        Initialize GEBCO data manager.

        Args:
            filepath: Path to GEBCO NetCDF file
            lon_bounds: (min_lon, max_lon) in degrees
            lat_bounds: (min_lat, max_lat) in degrees
            resolution: Output grid resolution
        """
        self.filepath = filepath
        self.lon_bounds = lon_bounds
        self.lat_bounds = lat_bounds
        self.resolution = resolution

        # Load and process data
        self._load_gebco_data()
        self._create_interpolators()
        self._create_masks()

    def _load_gebco_data(self):
        """Load GEBCO data from NetCDF file."""
        with nc.Dataset(self.filepath, 'r') as ds:
            # Get longitude and latitude
            lon = ds.variables['lon'][:]
            lat = ds.variables['lat'][:]

            # Find indices for the region of interest
            lon_idx = np.where((lon >= self.lon_bounds[0]) &
                              (lon <= self.lon_bounds[1]))[0]
            lat_idx = np.where((lat >= self.lat_bounds[0]) &
                              (lat <= self.lat_bounds[1]))[0]

            # Extract regional data
            lon_region = lon[lon_idx]
            lat_region = lat[lat_idx]
            elevation = ds.variables['elevation'][lat_idx, lon_idx]

            # Store coordinate arrays
            self.lon_grid = lon_region
            self.lat_grid = lat_region

            # Convert to local NED coordinates (meters)
            # Origin at southwest corner
            self.x_coords = (lon_region - lon_region[0]) * \
                          111000 * np.cos(np.radians(lat_region[0]))
            self.y_coords = (lat_region - lat_region[0]) * 111000

            # Create meshgrids
            self.lon_mesh, self.lat_mesh = np.meshgrid(lon_region, lat_region)
            self.x_mesh, self.y_mesh = np.meshgrid(self.x_coords, self.y_coords)

            # Store elevation data (positive=land, negative=sea)
            self.elevation_data = elevation

            # GEBCO already uses NED-compatible convention:
            # negative = underwater, positive = land
            # Transpose to (lon, lat) = (x, y) order for interpolator
            self.terrain_data = elevation.T  # Now shape is (lon, lat)

    def _create_interpolators(self):
        """Create interpolators for smooth queries."""
        # Create interpolator for elevation
        self.depth_interp = RegularGridInterpolator(
            (self.x_coords, self.y_coords),
            self.terrain_data,
            method='linear',
            bounds_error=False,
            fill_value=np.nan
        )

    def _create_masks(self):
        """Create ocean and land masks."""
        self.ocean_mask = self.terrain_data < 0
        self.land_mask = self.terrain_data >= 0

        # Calculate statistics
        self.ocean_ratio = np.sum(self.ocean_mask) / self.ocean_mask.size
        self.land_ratio = np.sum(self.land_mask) / self.land_mask.size

    def get_depth_at_latlon(self, lat: float, lon: float) -> float:
        """
        Get depth at geographic coordinates.

        Args:
            lat: Latitude in degrees
            lon: Longitude in degrees

        Returns:
            Depth in meters (positive value) or np.nan if out of bounds
        """
        # Convert to local coordinates
        if lon < self.lon_bounds[0] or lon > self.lon_bounds[1]:
            return np.nan
        if lat < self.lat_bounds[0] or lat > self.lat_bounds[1]:
            return np.nan

        x = (lon - self.lon_bounds[0]) * \
            111000 * np.cos(np.radians(self.lat_bounds[0]))
        y = (lat - self.lat_bounds[0]) * 111000

        # Interpolate
        terrain_z = self.depth_interp([x, y])[0]

        if np.isnan(terrain_z):
            return np.nan

        # Return positive depth for ocean
        return abs(terrain_z) if terrain_z < 0 else 0.0

    def get_terrain_z_at_position(self, x: float, y: float) -> float:
        """
        Get terrain z-coordinate at local NED position.

        Args:
            x: Local x coordinate in meters
            y: Local y coordinate in meters

        Returns:
            Terrain z-coordinate (negative for underwater)
        """
        terrain_z = self.depth_interp([x, y])[0]

        if np.isnan(terrain_z):
            # Return a safe default (e.g., deepest point)
            return self.terrain_data.min()

        return terrain_z

    def check_collision(self, x: float, y: float, z: float,
                       seafloor_margin: float = 5.0) -> Dict[str, Any]:
        """
        Check if position collides with terrain.

        Args:
            x, y, z: Position in NED coordinates
            seafloor_margin: Safety margin above seafloor

        Returns:
            Dictionary with collision info
        """
        # Get terrain at position
        terrain_z = self.get_terrain_z_at_position(x, y)

        result = {
            'collision': False,
            'type': 'none',
            'clearance': 0.0,
            'terrain_z': terrain_z
        }

        # Check seafloor collision
        if z < terrain_z + seafloor_margin:
            result['collision'] = True
            result['type'] = 'seafloor'
            result['clearance'] = z - terrain_z
            return result

        # Check land collision
        if terrain_z >= 0:
            result['collision'] = True
            result['type'] = 'land'
            result['clearance'] = z - terrain_z
            return result

        # No collision
        result['clearance'] = z - terrain_z
        return result

    def is_valid_position(self, x: float, y: float, z: float,
                         seafloor_margin: float = 5.0,
                         surface_margin: float = 3.0) -> bool:
        """
        Check if position is valid (no collision).

        Args:
            x, y, z: Position in NED coordinates
            seafloor_margin: Minimum clearance above seafloor
            surface_margin: Minimum depth below surface

        Returns:
            True if position is valid
        """
        # Check seafloor collision
        terrain_z = self.get_terrain_z_at_position(x, y)
        if z < terrain_z + seafloor_margin:
            return False

        # Check surface breach
        if z > -surface_margin:
            return False

        # Check land collision
        if terrain_z >= 0:
            return False

        return True

    def constrain_position(self, x: float, y: float, z: float,
                          seafloor_margin: float = 5.0,
                          surface_margin: float = 3.0) -> Tuple[float, float, float]:
        """
        Constrain position to safe depth bounds.

        Args:
            x, y, z: Position in NED coordinates
            seafloor_margin: Minimum clearance above seafloor
            surface_margin: Minimum depth below surface

        Returns:
            Constrained position (x, y, z)
        """
        terrain_z = self.get_terrain_z_at_position(x, y)

        # Constrain z
        z_min = max(terrain_z + seafloor_margin, -surface_margin)

        if z < z_min:
            z = z_min

        return x, y, z

    def get_statistics(self) -> Dict[str, Any]:
        """Get terrain statistics."""
        ocean_depths = -self.terrain_data[self.ocean_mask]

        stats = {
            'total_points': self.terrain_data.size,
            'ocean_ratio': self.ocean_ratio,
            'land_ratio': self.land_ratio,
            'area_km2': (self.x_coords.max() - self.x_coords.min()) * \
                       (self.y_coords.max() - self.y_coords.min()) / 1e6,
            'depth_stats': {
                'min_m': ocean_depths.min(),
                'max_m': ocean_depths.max(),
                'mean_m': ocean_depths.mean(),
                'std_m': ocean_depths.std()
            }
        }

        if self.land_ratio > 0:
            land_elev = self.terrain_data[self.land_mask]
            stats['land_stats'] = {
                'min_m': land_elev.min(),
                'max_m': land_elev.max(),
                'mean_m': land_elev.mean()
            }

        return stats

    def find_nearest_ocean(self, x: float, y: float,
                          max_distance: float = 500.0) -> Optional[Tuple[float, float]]:
        """
        Find nearest ocean point to a land position.

        Args:
            x, y: Position in local coordinates
            max_distance: Maximum search distance in meters

        Returns:
            (x, y) of nearest ocean point or None if not found
        """
        # Create distance array
        dist_sq = (self.x_mesh - x)**2 + (self.y_mesh - y)**2

        # Mask for ocean points within search radius
        ocean_in_radius = self.ocean_mask & (dist_sq <= max_distance**2)

        if not np.any(ocean_in_radius):
            return None

        # Find nearest ocean point
        min_idx = np.where(ocean_in_radius & (dist_sq == dist_sq[ocean_in_radius].min()))
        nearest_x = self.x_mesh[min_idx[0], min_idx[1]][0]
        nearest_y = self.y_mesh[min_idx[0], min_idx[1]][0]

        return nearest_x, nearest_y

    def export_to_terrain(self):
        """Export to gym-ocean Terrain object."""
        from .seafloor import Terrain

        return Terrain(
            terrain_data=self.terrain_data,
            x_bounds=(self.x_coords.min(), self.x_coords.max()),
            y_bounds=(self.y_coords.min(), self.y_coords.max()),
            use_ned=True
        )

    def extract_subregion(
        self,
        center_x: float,
        center_y: float,
        size_x: float = 500.0,
        size_y: float = 500.0,
        resolution: int = 100
    ) -> 'Terrain':
        """
        Extract a small subregion for AUV simulation.

        Args:
            center_x: Center x coordinate in local meters
            center_y: Center y coordinate in local meters
            size_x: Width of region in meters (default 500m)
            size_y: Height of region in meters (default 500m)
            resolution: Grid resolution for output terrain

        Returns:
            Terrain object for the subregion
        """
        from .seafloor import Terrain
        from scipy.interpolate import RegularGridInterpolator

        # Calculate bounds
        x_min = center_x - size_x / 2
        x_max = center_x + size_x / 2
        y_min = center_y - size_y / 2
        y_max = center_y + size_y / 2

        # Clamp to available data range
        x_min = max(x_min, self.x_coords.min())
        x_max = min(x_max, self.x_coords.max())
        y_min = max(y_min, self.y_coords.min())
        y_max = min(y_max, self.y_coords.max())

        # Create new grid
        x_new = np.linspace(x_min, x_max, resolution)
        y_new = np.linspace(y_min, y_max, resolution)
        X_new, Y_new = np.meshgrid(x_new, y_new, indexing='ij')

        # Interpolate terrain data
        points = np.column_stack([X_new.ravel(), Y_new.ravel()])
        terrain_values = self.depth_interp(points).reshape(resolution, resolution)

        # Handle NaN values
        if np.any(np.isnan(terrain_values)):
            mean_val = np.nanmean(terrain_values)
            terrain_values = np.nan_to_num(terrain_values, nan=mean_val)

        return Terrain(
            terrain_data=terrain_values,
            x_bounds=(x_min, x_max),
            y_bounds=(y_min, y_max),
            use_ned=True
        )

    def extract_subregion_latlon(
        self,
        center_lon: float,
        center_lat: float,
        size_m: float = 500.0,
        resolution: int = 100
    ) -> 'Terrain':
        """
        Extract subregion by geographic coordinates.

        Args:
            center_lon: Center longitude in degrees
            center_lat: Center latitude in degrees
            size_m: Size of region in meters (square)
            resolution: Grid resolution

        Returns:
            Terrain object for the subregion (coordinates in local meters)
        """
        # Convert lat/lon to local coordinates
        center_x = (center_lon - self.lon_bounds[0]) * \
                   111000 * np.cos(np.radians(self.lat_bounds[0]))
        center_y = (center_lat - self.lat_bounds[0]) * 111000

        return self.extract_subregion(
            center_x=center_x,
            center_y=center_y,
            size_x=size_m,
            size_y=size_m,
            resolution=resolution
        )

    def find_deep_ocean_center(
        self,
        min_depth: float = 100.0,
        margin: float = 1000.0
    ) -> Optional[Tuple[float, float]]:
        """
        Find a good center point in deep ocean for AUV simulation.

        Args:
            min_depth: Minimum required depth in meters
            margin: Margin from edges in meters

        Returns:
            (center_x, center_y) or None if not found
        """
        # Create mask for deep ocean areas
        deep_mask = self.terrain_data < -min_depth

        # Apply margin from edges
        margin_idx_x = int(margin / (self.x_coords[1] - self.x_coords[0]))
        margin_idx_y = int(margin / (self.y_coords[1] - self.y_coords[0]))

        if margin_idx_x > 0 and margin_idx_y > 0:
            inner_mask = np.zeros_like(deep_mask)
            inner_mask[margin_idx_x:-margin_idx_x, margin_idx_y:-margin_idx_y] = True
            deep_mask = deep_mask & inner_mask

        if not np.any(deep_mask):
            return None

        # Find deepest point in valid area
        masked_terrain = np.where(deep_mask, self.terrain_data, 0)
        min_idx = np.unravel_index(np.argmin(masked_terrain), masked_terrain.shape)

        center_x = self.x_coords[min_idx[0]]
        center_y = self.y_coords[min_idx[1]]

        return center_x, center_y
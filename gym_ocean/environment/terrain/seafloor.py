"""
Seafloor terrain model with NED coordinate convention.

This module provides a unified terrain model for underwater vehicle simulation.
All coordinates follow the NED (North-East-Down) convention where:
- z = 0 is the water surface
- z < 0 is underwater (negative values)
- The seafloor is at the most negative z coordinate

Supports loading real bathymetry data from various formats:
- NumPy .npy files
- CSV files
- NetCDF files (GEBCO, ETOPO)
- GeoTIFF files

Also supports procedural terrain generation via TerrainGenerator.
"""

from typing import Optional, Tuple, List, Dict, Any
from pathlib import Path

import numpy as np


class Terrain:
    """
    Unified seafloor terrain model with NED coordinate convention.

    Coordinate Convention (NED - North-East-Down):
        - z = 0 is the water surface
        - z < 0 is underwater (negative values)
        - The seafloor is at the most negative z

    Internal Storage:
        - terrain_data: 2D array of seafloor z-coordinates (NEGATIVE values)
        - Example: terrain_data[i,j] = -50.0 means seafloor is at z=-50m (50m deep)

    This matches the AUV position convention where z=-25 means 25m underwater.

    Attributes:
        terrain_data: 2D array of seafloor z-coordinates (negative for underwater)
        x_min, x_max: X spatial bounds
        y_min, y_max: Y spatial bounds
        resolution: Grid resolution (points per axis)
    """

    def __init__(
        self,
        terrain_data: Optional[np.ndarray] = None,
        terrain_file: Optional[str] = None,
        x_bounds: Tuple[float, float] = (0, 100),
        y_bounds: Tuple[float, float] = (0, 100),
        default_depth: float = 50.0,
        seafloor_z: Optional[float] = None,
        resolution: int = 50,
        use_ned: bool = True
    ):
        """
        Initialize terrain model.

        Args:
            terrain_data: 2D array of terrain data. If use_ned=True (default),
                         values should be negative z-coordinates (e.g., -50 for 50m deep).
                         If use_ned=False, values are positive depths for backward compat.
            terrain_file: Path to .npy terrain file (if provided)
            x_bounds: X spatial bounds (min, max) in meters
            y_bounds: Y spatial bounds (min, max) in meters
            default_depth: Default water depth (positive value, used if no terrain_data).
                          Will be converted to seafloor_z = -default_depth.
            seafloor_z: Default seafloor z-coordinate (negative, preferred over default_depth).
                       If both provided, seafloor_z takes precedence.
            resolution: Grid resolution for flat terrain (when no data provided)
            use_ned: If True, terrain_data is in NED (negative z for depth).
                    If False, terrain_data contains positive depth values (legacy).
        """
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.resolution = resolution

        # Determine default seafloor z-coordinate
        if seafloor_z is not None:
            self._default_seafloor_z = seafloor_z
        else:
            self._default_seafloor_z = -abs(default_depth)

        # For backward compatibility
        self.default_depth = abs(default_depth)

        # Load terrain data
        if terrain_data is not None:
            if use_ned:
                # Data is already in NED (negative z)
                self.terrain_data = np.asarray(terrain_data, dtype=np.float64)
            else:
                # Data is positive depth, convert to NED
                self.terrain_data = -np.abs(np.asarray(terrain_data, dtype=np.float64))
        elif terrain_file is not None:
            loaded = np.load(terrain_file)
            # Assume legacy files use positive depth
            if np.mean(loaded) > 0:
                self.terrain_data = -np.abs(loaded)
            else:
                self.terrain_data = loaded
        else:
            # Create flat terrain at default seafloor z
            self.terrain_data = np.ones((resolution, resolution)) * self._default_seafloor_z

    # =========================================================================
    # Core Query Methods (NED-consistent)
    # =========================================================================

    def get_seafloor_z(self, x: float, y: float) -> float:
        """
        Get seafloor z-coordinate at position (NED convention).

        Args:
            x, y: Horizontal position in meters

        Returns:
            Seafloor z-coordinate (negative value, e.g., -50.0 for 50m deep seafloor)
        """
        row_idx, col_idx = self._get_grid_indices(x, y)
        return float(self.terrain_data[row_idx, col_idx])

    def get_water_depth(self, x: float, y: float) -> float:
        """
        Get water column depth at position (positive value for convenience).

        This is a convenience method returning the positive depth value,
        calculated as -get_seafloor_z(x, y).

        Args:
            x, y: Horizontal position in meters

        Returns:
            Water depth (positive value, e.g., 50.0 for 50m deep water)
        """
        return -self.get_seafloor_z(x, y)

    def get_clearance(self, x: float, y: float, z: float) -> float:
        """
        Get vertical clearance from vehicle to seafloor.

        Both the vehicle z and seafloor z are in NED convention (negative for underwater).
        Clearance = z_vehicle - z_seafloor

        Args:
            x, y: Horizontal position in meters
            z: Vehicle z-coordinate (negative for underwater, e.g., -25 for 25m deep)

        Returns:
            Clearance in meters (positive = above seafloor, negative = below/collision)

        Example:
            Vehicle at z=-25, seafloor at z=-50:
            clearance = -25 - (-50) = 25m above seafloor
        """
        seafloor_z = self.get_seafloor_z(x, y)
        return z - seafloor_z

    def is_above_seafloor(self, x: float, y: float, z: float, margin: float = 1.0) -> bool:
        """
        Check if position is safely above seafloor.

        Args:
            x, y: Horizontal position in meters
            z: Vehicle z-coordinate (negative for underwater)
            margin: Safety margin in meters

        Returns:
            True if vehicle is at least `margin` meters above seafloor
        """
        return self.get_clearance(x, y, z) >= margin

    def get_safe_depth_range(
        self,
        x: float,
        y: float,
        surface_margin: float = 2.0,
        seafloor_margin: float = 3.0
    ) -> Tuple[float, float]:
        """
        Get safe z-coordinate range for vehicle at position.

        Args:
            x, y: Horizontal position in meters
            surface_margin: Minimum distance from surface (meters)
            seafloor_margin: Minimum distance from seafloor (meters)

        Returns:
            (z_max, z_min) tuple of safe z-coordinates (both negative).
            z_max is closest to surface, z_min is closest to seafloor.

        Example:
            Seafloor at z=-50, margins of 2m surface, 3m seafloor:
            Returns (-2.0, -47.0) meaning vehicle can be between z=-2 and z=-47
        """
        seafloor_z = self.get_seafloor_z(x, y)
        z_max = -surface_margin  # Closest to surface
        z_min = seafloor_z + seafloor_margin  # Closest to seafloor

        # Ensure valid range (z_max > z_min in NED)
        if z_max < z_min:
            # Not enough space, return midpoint
            mid = (z_max + z_min) / 2
            return (mid, mid)

        return (z_max, z_min)

    # =========================================================================
    # Path Constraint Methods
    # =========================================================================

    def is_path_valid(
        self,
        waypoints: np.ndarray,
        seafloor_margin: float = 3.0,
        surface_margin: float = 2.0,
        n_samples: int = 100
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Check if path is valid (doesn't intersect seafloor or surface).

        Args:
            waypoints: Array of shape (n, 3) with [x, y, z] coordinates (NED)
            seafloor_margin: Minimum clearance above seafloor
            surface_margin: Minimum distance from surface
            n_samples: Number of interpolation samples along path

        Returns:
            (is_valid, violation_points) tuple.
            violation_points is array of [x, y, z] points that violate constraints,
            or None if path is valid.
        """
        waypoints = np.asarray(waypoints)
        if waypoints.ndim != 2 or waypoints.shape[1] != 3:
            raise ValueError("waypoints must be shape (n, 3)")

        if len(waypoints) < 2:
            # Single point, just check that point
            x, y, z = waypoints[0]
            z_max, z_min = self.get_safe_depth_range(x, y, surface_margin, seafloor_margin)
            if z_min <= z <= z_max:
                return (True, None)
            else:
                return (False, waypoints)

        # Sample along path
        violations = []
        total_segments = len(waypoints) - 1
        samples_per_segment = max(1, n_samples // total_segments)

        for i in range(total_segments):
            p0 = waypoints[i]
            p1 = waypoints[i + 1]

            for t in np.linspace(0, 1, samples_per_segment):
                point = p0 + t * (p1 - p0)
                x, y, z = point

                z_max, z_min = self.get_safe_depth_range(x, y, surface_margin, seafloor_margin)

                if z > z_max:  # Too close to surface
                    violations.append(point)
                elif z < z_min:  # Too close to seafloor
                    violations.append(point)

        if violations:
            return (False, np.array(violations))
        return (True, None)

    def constrain_waypoints(
        self,
        waypoints: np.ndarray,
        seafloor_margin: float = 3.0,
        surface_margin: float = 2.0
    ) -> np.ndarray:
        """
        Adjust waypoints to ensure path doesn't violate terrain constraints.

        Args:
            waypoints: Original waypoints (n, 3) in NED coordinates
            seafloor_margin: Minimum clearance above seafloor
            surface_margin: Minimum distance from surface

        Returns:
            Adjusted waypoints with safe z-coordinates
        """
        waypoints = np.asarray(waypoints).copy()

        for i in range(len(waypoints)):
            x, y, z = waypoints[i]
            z_max, z_min = self.get_safe_depth_range(x, y, surface_margin, seafloor_margin)

            # Clamp z to safe range
            waypoints[i, 2] = np.clip(z, z_min, z_max)

        return waypoints

    # =========================================================================
    # Grid Utilities
    # =========================================================================

    def _get_grid_indices(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices.
        
        Returns:
            (row_idx, col_idx) for terrain_data[row, col] access.
            row corresponds to y, col corresponds to x.
        """
        # terrain_data shape is (ny, nx) where rows=y, cols=x
        ny, nx = self.terrain_data.shape

        # Normalize to [0, 1]
        x_norm = np.clip((x - self.x_min) / (self.x_max - self.x_min + 1e-10), 0, 1)
        y_norm = np.clip((y - self.y_min) / (self.y_max - self.y_min + 1e-10), 0, 1)

        # Get grid indices (row = y direction, col = x direction)
        col_idx = int((nx - 1) * x_norm)  # x -> column
        row_idx = int((ny - 1) * y_norm)  # y -> row

        # Ensure within bounds
        col_idx = min(max(col_idx, 0), nx - 1)
        row_idx = min(max(row_idx, 0), ny - 1)

        return row_idx, col_idx

    def get_terrain_grid(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get terrain as meshgrid for visualization.

        Returns:
            (X, Y, Z) tuple where X, Y are meshgrid coordinates and
            Z is the seafloor z-coordinates (negative for underwater).
        """
        x = np.linspace(self.x_min, self.x_max, self.terrain_data.shape[0])
        y = np.linspace(self.y_min, self.y_max, self.terrain_data.shape[1])
        X, Y = np.meshgrid(x, y, indexing='ij')
        return X, Y, self.terrain_data

    # =========================================================================
    # Procedural Generation Class Methods
    # =========================================================================

    @classmethod
    def generate_flat(
        cls,
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        seafloor_z: float = -50.0,
        resolution: int = 50
    ) -> 'Terrain':
        """
        Generate flat seafloor at specified depth.

        Args:
            x_bounds: X spatial bounds (min, max)
            y_bounds: Y spatial bounds (min, max)
            seafloor_z: Seafloor z-coordinate (negative, e.g., -50 for 50m deep)
            resolution: Grid resolution

        Returns:
            Terrain with flat seafloor
        """
        terrain_data = np.ones((resolution, resolution)) * seafloor_z
        return cls(
            terrain_data=terrain_data,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            seafloor_z=seafloor_z,
            resolution=resolution,
            use_ned=True
        )

    @classmethod
    def generate_slope(
        cls,
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        shallow_z: float = -20.0,
        deep_z: float = -80.0,
        direction: str = 'north',
        resolution: int = 50
    ) -> 'Terrain':
        """
        Generate sloped seafloor (continental shelf style).

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            shallow_z: Z-coordinate at shallow end (negative, closer to 0)
            deep_z: Z-coordinate at deep end (negative, more negative than shallow_z)
            direction: Slope direction - 'north' (x+), 'south' (x-), 'east' (y+), 'west' (y-)
            resolution: Grid resolution

        Returns:
            Terrain with sloped seafloor
        """
        x = np.linspace(0, 1, resolution)
        y = np.linspace(0, 1, resolution)
        X, Y = np.meshgrid(x, y, indexing='ij')

        if direction == 'north':
            t = X
        elif direction == 'south':
            t = 1 - X
        elif direction == 'east':
            t = Y
        elif direction == 'west':
            t = 1 - Y
        else:
            t = X

        # Interpolate from shallow to deep
        terrain_data = shallow_z + (deep_z - shallow_z) * t

        return cls(
            terrain_data=terrain_data,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            seafloor_z=np.mean([shallow_z, deep_z]),
            resolution=resolution,
            use_ned=True
        )

    @classmethod
    def generate_with_features(
        cls,
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -50.0,
        features: Optional[List[Dict[str, Any]]] = None,
        resolution: int = 100,
        noise_amplitude: float = 0.0
    ) -> 'Terrain':
        """
        Generate terrain with geological features.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate (negative)
            features: List of feature definitions. Each dict can have:
                - type: 'seamount', 'canyon', 'ridge', 'shelf'
                - center/start/end: Position parameters
                - height/depth: Feature height (for seamounts, ridges) or depth (for canyons)
                - radius/width: Feature extent
                - shape: 'gaussian', 'cone', 'plateau' (for seamounts)
            resolution: Grid resolution
            noise_amplitude: Random noise to add (meters)

        Returns:
            Terrain with specified features

        Example:
            terrain = Terrain.generate_with_features(
                base_z=-50.0,
                features=[
                    {'type': 'seamount', 'center': (50, 0), 'height': 20, 'radius': 30},
                    {'type': 'canyon', 'start': (0, -50), 'end': (100, -50), 'depth': 15, 'width': 20},
                ]
            )
        """
        # Import generator
        from .generator import TerrainGenerator

        # Create base terrain
        terrain = cls.generate_flat(x_bounds, y_bounds, base_z, resolution)

        if features:
            generator = TerrainGenerator(terrain)

            for feature in features:
                ftype = feature.get('type', '').lower()

                if ftype == 'seamount':
                    generator.add_seamount(
                        center=feature.get('center', (0, 0)),
                        height=feature.get('height', 20),
                        radius=feature.get('radius', 30),
                        shape=feature.get('shape', 'gaussian')
                    )
                elif ftype == 'canyon':
                    generator.add_canyon(
                        start=feature.get('start', (0, 0)),
                        end=feature.get('end', (100, 0)),
                        depth=feature.get('depth', 20),
                        width=feature.get('width', 20)
                    )
                elif ftype == 'ridge':
                    generator.add_ridge(
                        start=feature.get('start', (0, 0)),
                        end=feature.get('end', (100, 0)),
                        height=feature.get('height', 15),
                        width=feature.get('width', 30)
                    )
                elif ftype == 'shelf':
                    generator.add_continental_shelf(
                        position=feature.get('position', 0),
                        transition_width=feature.get('width', 30),
                        shallow_z=feature.get('shallow_z', -20),
                        deep_z=feature.get('deep_z', -80)
                    )

            if noise_amplitude > 0:
                generator.add_noise(amplitude=noise_amplitude)

            terrain = generator.build()

        return terrain

    # =========================================================================
    # File Loading Methods
    # =========================================================================

    @classmethod
    def from_file(
        cls,
        filename: str,
        x_bounds: Tuple[float, float] = (0, 100),
        y_bounds: Tuple[float, float] = (0, 100),
        use_ned: bool = False
    ) -> 'Terrain':
        """
        Create terrain from .npy file.

        Args:
            filename: Path to terrain .npy file
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            use_ned: If True, assume data is already in NED (negative z).
                    If False (default), assume positive depth values.

        Returns:
            Terrain instance
        """
        data = np.load(filename)
        return cls(
            terrain_data=data,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            use_ned=use_ned
        )

    @classmethod
    def from_objects_legacy(cls) -> 'Terrain':
        """
        Load terrain from legacy objects/terrain.npy location.

        Returns:
            Terrain instance with legacy data
        """
        legacy_path = Path(__file__).parent.parent.parent / 'objects' / 'terrain.npy'
        if legacy_path.exists():
            return cls.from_file(str(legacy_path), use_ned=False)
        else:
            return cls()

    @classmethod
    def from_csv(
        cls,
        filepath: str,
        x_col: str = 'x',
        y_col: str = 'y',
        depth_col: str = 'depth',
        resolution: int = 100,
        x_bounds: Optional[Tuple[float, float]] = None,
        y_bounds: Optional[Tuple[float, float]] = None,
        depth_is_positive: bool = True
    ) -> 'Terrain':
        """
        Load terrain from CSV file with scattered depth points.

        Args:
            filepath: Path to CSV file
            x_col: Column name for x coordinates
            y_col: Column name for y coordinates
            depth_col: Column name for depth values
            resolution: Grid resolution for interpolation
            x_bounds: Optional x bounds (auto-detect if None)
            y_bounds: Optional y bounds (auto-detect if None)
            depth_is_positive: If True, depth values in CSV are positive (e.g., 50 = 50m deep).
                              If False, values are z-coordinates (negative for underwater).

        Returns:
            Terrain instance

        Example CSV format:
            x,y,depth
            0.0,0.0,50.5
            1.0,0.0,51.2
            ...
        """
        import pandas as pd
        from scipy.interpolate import griddata

        df = pd.read_csv(filepath)
        x_data = df[x_col].values
        y_data = df[y_col].values
        z_data = df[depth_col].values

        # Auto-detect bounds if not provided
        if x_bounds is None:
            x_bounds = (x_data.min(), x_data.max())
        if y_bounds is None:
            y_bounds = (y_data.min(), y_data.max())

        # Create regular grid
        x_grid = np.linspace(x_bounds[0], x_bounds[1], resolution)
        y_grid = np.linspace(y_bounds[0], y_bounds[1], resolution)
        X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')

        # Interpolate to regular grid
        terrain_data = griddata(
            np.column_stack([x_data, y_data]),
            z_data,
            (X, Y),
            method='cubic'
        )

        # Fill NaN with mean
        mean_val = np.nanmean(terrain_data)
        terrain_data = np.nan_to_num(terrain_data, nan=mean_val)

        # Convert to NED if needed
        if depth_is_positive:
            terrain_data = -np.abs(terrain_data)

        return cls(
            terrain_data=terrain_data,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            resolution=resolution,
            use_ned=True
        )

    @classmethod
    def from_netcdf(
        cls,
        filepath: str,
        lon_bounds: Optional[Tuple[float, float]] = None,
        lat_bounds: Optional[Tuple[float, float]] = None,
        depth_var: str = 'elevation',
        lon_var: str = 'lon',
        lat_var: str = 'lat',
        resolution: Optional[int] = None
    ) -> 'Terrain':
        """
        Load terrain from NetCDF file (GEBCO, ETOPO format).

        Args:
            filepath: Path to NetCDF file
            lon_bounds: Longitude bounds (min, max) in degrees
            lat_bounds: Latitude bounds (min, max) in degrees
            depth_var: Variable name for depth/elevation data
            lon_var: Variable name for longitude
            lat_var: Variable name for latitude
            resolution: Optional target resolution (downsample if specified)

        Returns:
            Terrain instance

        Note:
            GEBCO/ETOPO use 'elevation' where negative = ocean depth.
            This matches our NED convention, so we use values directly.
        """
        try:
            import netCDF4 as nc
        except ImportError:
            raise ImportError(
                "netCDF4 is required for loading NetCDF files. "
                "Install with: pip install netCDF4"
            )

        dataset = nc.Dataset(filepath, 'r')

        try:
            lon = dataset.variables[lon_var][:]
            lat = dataset.variables[lat_var][:]
            elevation = dataset.variables[depth_var][:]

            # Apply bounds if specified
            if lon_bounds is not None:
                lon_mask = (lon >= lon_bounds[0]) & (lon <= lon_bounds[1])
                lon_idx = np.where(lon_mask)[0]
            else:
                lon_idx = np.arange(len(lon))

            if lat_bounds is not None:
                lat_mask = (lat >= lat_bounds[0]) & (lat <= lat_bounds[1])
                lat_idx = np.where(lat_mask)[0]
            else:
                lat_idx = np.arange(len(lat))

            # Extract subset
            lon_subset = lon[lon_idx]
            lat_subset = lat[lat_idx]
            elevation_subset = elevation[np.ix_(lat_idx, lon_idx)]

            # Convert to local meters (approximate)
            lat_center = (lat_subset.min() + lat_subset.max()) / 2
            m_per_deg_lon = 111000 * np.cos(np.radians(lat_center))
            m_per_deg_lat = 111000

            x_bounds = (0, (lon_subset.max() - lon_subset.min()) * m_per_deg_lon)
            y_bounds = (0, (lat_subset.max() - lat_subset.min()) * m_per_deg_lat)

            # GEBCO/ETOPO: negative = ocean depth (matches NED)
            # Use directly, no sign flip needed
            terrain_data = np.array(elevation_subset)

            # Downsample if requested
            if resolution is not None and resolution < min(terrain_data.shape):
                from scipy.ndimage import zoom
                zoom_factor = resolution / max(terrain_data.shape)
                terrain_data = zoom(terrain_data, zoom_factor, order=1)

            return cls(
                terrain_data=terrain_data.T,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                resolution=terrain_data.shape[0],
                use_ned=True
            )
        finally:
            dataset.close()

    @classmethod
    def from_geotiff(
        cls,
        filepath: str,
        x_bounds: Optional[Tuple[float, float]] = None,
        y_bounds: Optional[Tuple[float, float]] = None,
        resolution: Optional[int] = None,
        elevation_is_negative: bool = True
    ) -> 'Terrain':
        """
        Load terrain from GeoTIFF file.

        Args:
            filepath: Path to GeoTIFF file
            x_bounds: Optional x bounds in file coordinates
            y_bounds: Optional y bounds in file coordinates
            resolution: Optional target resolution
            elevation_is_negative: If True, negative values in file are ocean depth (NED).
                                  If False, positive values are depth.

        Returns:
            Terrain instance
        """
        try:
            import rasterio
        except ImportError:
            raise ImportError(
                "rasterio is required for loading GeoTIFF files. "
                "Install with: pip install rasterio"
            )

        with rasterio.open(filepath) as src:
            terrain_data = src.read(1).astype(np.float64)

            # Get bounds from file metadata
            bounds = src.bounds
            if x_bounds is None:
                x_bounds = (bounds.left, bounds.right)
            if y_bounds is None:
                y_bounds = (bounds.bottom, bounds.top)

            # Handle nodata values
            nodata = src.nodata
            if nodata is not None:
                terrain_data = np.where(
                    terrain_data == nodata,
                    np.nan,
                    terrain_data
                )
                mean_val = np.nanmean(terrain_data)
                terrain_data = np.nan_to_num(terrain_data, nan=mean_val)

            # Downsample if requested
            if resolution is not None and resolution < min(terrain_data.shape):
                from scipy.ndimage import zoom
                zoom_factor = resolution / max(terrain_data.shape)
                terrain_data = zoom(terrain_data, zoom_factor, order=1)

            # Convert to NED if needed
            if not elevation_is_negative:
                # Positive depth values, convert to negative z
                terrain_data = -np.abs(terrain_data)
            # else: already negative for ocean depth

            return cls(
                terrain_data=terrain_data,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                resolution=terrain_data.shape[0],
                use_ned=True
            )

    @classmethod
    def from_gebco(
        cls,
        filepath: str,
        lon_bounds: Tuple[float, float],
        lat_bounds: Tuple[float, float],
        resolution: int = 100
    ) -> 'Terrain':
        """
        Convenience method for loading GEBCO bathymetry data.

        GEBCO (General Bathymetric Chart of the Oceans) provides global
        ocean depth data. Download from: https://www.gebco.net/

        Args:
            filepath: Path to GEBCO NetCDF file
            lon_bounds: Longitude bounds (min, max) in degrees
            lat_bounds: Latitude bounds (min, max) in degrees
            resolution: Target grid resolution

        Returns:
            Terrain instance
        """
        return cls.from_netcdf(
            filepath=filepath,
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
            depth_var='elevation',
            lon_var='lon',
            lat_var='lat',
            resolution=resolution
        )

    # =========================================================================
    # Export Methods
    # =========================================================================

    def to_npy(self, filepath: str, save_as_depth: bool = False) -> None:
        """
        Save terrain data to NumPy .npy file.

        Args:
            filepath: Output file path
            save_as_depth: If True, save as positive depth values.
                          If False (default), save in NED (negative z).
        """
        if save_as_depth:
            np.save(filepath, -self.terrain_data)
        else:
            np.save(filepath, self.terrain_data)

    def to_csv(self, filepath: str, save_as_depth: bool = True) -> None:
        """
        Export terrain data to CSV file.

        Args:
            filepath: Output file path
            save_as_depth: If True (default), save depth as positive values.
                          If False, save z-coordinates (negative).
        """
        import pandas as pd

        x = np.linspace(self.x_min, self.x_max, self.terrain_data.shape[0])
        y = np.linspace(self.y_min, self.y_max, self.terrain_data.shape[1])

        data = []
        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                z_val = self.terrain_data[i, j]
                if save_as_depth:
                    z_val = -z_val  # Convert to positive depth
                data.append([xi, yj, z_val])

        col_name = 'depth' if save_as_depth else 'z'
        df = pd.DataFrame(data, columns=['x', 'y', col_name])
        df.to_csv(filepath, index=False)

    # =========================================================================
    # Visualization
    # =========================================================================

    def visualize(self, save_path: Optional[str] = None, show: bool = True) -> None:
        """
        Visualize terrain in 3D.

        Args:
            save_path: Path to save figure (optional)
            show: Whether to display the figure
        """
        import matplotlib.pyplot as plt

        X, Y, Z = self.get_terrain_grid()

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Plot surface (Z is already negative, so deeper areas are more negative)
        surf = ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.8)

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m) - NED')
        ax.set_title('Seafloor Terrain (NED Coordinates)')

        # Add colorbar
        fig.colorbar(surf, label='Seafloor Z (m)', shrink=0.6)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close()

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """Get spatial bounds."""
        return {
            'x': (self.x_min, self.x_max),
            'y': (self.y_min, self.y_max),
            'z': (self.terrain_data.min(), 0)  # From deepest point to surface
        }

    @property
    def shape(self) -> Tuple[int, int]:
        """Get terrain grid shape."""
        return self.terrain_data.shape

    @property
    def min_seafloor_z(self) -> float:
        """Get minimum (deepest) seafloor z-coordinate."""
        return float(self.terrain_data.min())

    @property
    def max_seafloor_z(self) -> float:
        """Get maximum (shallowest) seafloor z-coordinate."""
        return float(self.terrain_data.max())

    def __repr__(self) -> str:
        return (
            f"Terrain(shape={self.shape}, "
            f"x=[{self.x_min:.1f}, {self.x_max:.1f}], "
            f"y=[{self.y_min:.1f}, {self.y_max:.1f}], "
            f"z=[{self.min_seafloor_z:.1f}, {self.max_seafloor_z:.1f}])"
        )

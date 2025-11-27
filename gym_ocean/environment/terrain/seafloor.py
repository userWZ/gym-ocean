"""
Seafloor terrain model.

Refactored from objects/terrain.py with improvements.
Supports loading real bathymetry data from various formats:
- NumPy .npy files
- CSV files
- NetCDF files (GEBCO, ETOPO)
- GeoTIFF files
"""

from typing import Optional, Tuple, Union
from pathlib import Path

import numpy as np


class Terrain:
    """
    Seafloor terrain model.
    
    Provides terrain height data for:
    - Obstacle placement
    - Current modeling (depth-dependent currents)
    - Visualization
    - Collision avoidance with seafloor
    
    Attributes:
        terrain_data: 2D array of terrain heights
        x_bounds: Spatial bounds in x (min, max)
        y_bounds: Spatial bounds in y (min, max)
    """
    
    def __init__(
        self,
        terrain_data: Optional[np.ndarray] = None,
        terrain_file: Optional[str] = None,
        x_bounds: Tuple[float, float] = (0, 100),
        y_bounds: Tuple[float, float] = (0, 100),
        default_depth: float = 50.0
    ):
        """
        Initialize terrain model.
        
        Args:
            terrain_data: 2D terrain height array (if provided)
            terrain_file: Path to .npy terrain file (if provided)
            x_bounds: X spatial bounds (min, max)
            y_bounds: Y spatial bounds (min, max)
            default_depth: Default depth if no terrain data
        """
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.default_depth = default_depth
        
        # Load terrain data
        if terrain_data is not None:
            self.terrain_data = terrain_data
        elif terrain_file is not None:
            self.terrain_data = np.load(terrain_file)
        else:
            # Create flat terrain
            self.terrain_data = np.ones((50, 50)) * default_depth
    
    @classmethod
    def from_file(
        cls,
        filename: str,
        x_bounds: Tuple[float, float] = (0, 100),
        y_bounds: Tuple[float, float] = (0, 100)
    ) -> 'Terrain':
        """
        Create terrain from .npy file.
        
        Args:
            filename: Path to terrain .npy file
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            
        Returns:
            Terrain instance
        """
        return cls(terrain_file=filename, x_bounds=x_bounds, y_bounds=y_bounds)
    
    @classmethod
    def from_objects_legacy(cls) -> 'Terrain':
        """
        Load terrain from legacy objects/terrain.npy location.

        Returns:
            Terrain instance with legacy data
        """
        legacy_path = Path(__file__).parent.parent.parent / 'objects' / 'terrain.npy'
        if legacy_path.exists():
            return cls.from_file(str(legacy_path))
        else:
            return cls()  # Flat terrain

    @classmethod
    def from_csv(
        cls,
        filepath: str,
        x_col: str = 'x',
        y_col: str = 'y',
        depth_col: str = 'depth',
        resolution: int = 100,
        x_bounds: Optional[Tuple[float, float]] = None,
        y_bounds: Optional[Tuple[float, float]] = None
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
        X, Y = np.meshgrid(x_grid, y_grid)

        # Interpolate to regular grid
        terrain_data = griddata(
            np.column_stack([x_data, y_data]),
            z_data,
            (X, Y),
            method='cubic'
        )

        # Fill NaN with mean depth
        mean_depth = np.nanmean(terrain_data)
        terrain_data = np.nan_to_num(terrain_data, nan=mean_depth)

        return cls(
            terrain_data=terrain_data.T,  # Transpose to match (x, y) indexing
            x_bounds=x_bounds,
            y_bounds=y_bounds,
            default_depth=mean_depth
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
            GEBCO data uses 'elevation' where positive = land, negative = ocean depth.
            This method converts to positive depth values.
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
            # 1 degree ≈ 111km at equator
            lat_center = (lat_subset.min() + lat_subset.max()) / 2
            m_per_deg_lon = 111000 * np.cos(np.radians(lat_center))
            m_per_deg_lat = 111000

            x_bounds = (0, (lon_subset.max() - lon_subset.min()) * m_per_deg_lon)
            y_bounds = (0, (lat_subset.max() - lat_subset.min()) * m_per_deg_lat)

            # Convert elevation to depth (GEBCO: negative = underwater)
            # We want positive depth values
            terrain_data = -elevation_subset  # Flip sign: ocean depth becomes positive

            # Downsample if requested
            if resolution is not None and resolution < terrain_data.shape[0]:
                from scipy.ndimage import zoom
                zoom_factor = resolution / max(terrain_data.shape)
                terrain_data = zoom(terrain_data, zoom_factor, order=1)

            # Ensure terrain_data is 2D array
            terrain_data = np.array(terrain_data)

            return cls(
                terrain_data=terrain_data.T,  # Transpose for (x, y) indexing
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                default_depth=float(np.mean(terrain_data[terrain_data > 0]))
            )
        finally:
            dataset.close()

    @classmethod
    def from_geotiff(
        cls,
        filepath: str,
        x_bounds: Optional[Tuple[float, float]] = None,
        y_bounds: Optional[Tuple[float, float]] = None,
        resolution: Optional[int] = None
    ) -> 'Terrain':
        """
        Load terrain from GeoTIFF file.

        Args:
            filepath: Path to GeoTIFF file
            x_bounds: Optional x bounds in file coordinates
            y_bounds: Optional y bounds in file coordinates
            resolution: Optional target resolution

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
            # Read the first band
            terrain_data = src.read(1)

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
            if resolution is not None and resolution < terrain_data.shape[0]:
                from scipy.ndimage import zoom
                zoom_factor = resolution / max(terrain_data.shape)
                terrain_data = zoom(terrain_data, zoom_factor, order=1)

            # Convert to positive depth if needed
            if terrain_data.mean() < 0:
                terrain_data = -terrain_data

            return cls(
                terrain_data=terrain_data,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                default_depth=float(np.mean(terrain_data))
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

    def to_npy(self, filepath: str) -> None:
        """
        Save terrain data to NumPy .npy file.

        Args:
            filepath: Output file path
        """
        np.save(filepath, self.terrain_data)

    def to_csv(self, filepath: str) -> None:
        """
        Export terrain data to CSV file.

        Args:
            filepath: Output file path
        """
        import pandas as pd

        x_grid, y_grid = self.terrain_data.shape
        x = np.linspace(self.x_min, self.x_max, x_grid)
        y = np.linspace(self.y_min, self.y_max, y_grid)

        data = []
        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                data.append([xi, yj, self.terrain_data[i, j]])

        df = pd.DataFrame(data, columns=['x', 'y', 'depth'])
        df.to_csv(filepath, index=False)
    
    def get_depth_at_position(self, x: float, y: float) -> float:
        """
        Get terrain depth at specific position.
        
        Args:
            x, y: Position coordinates
            
        Returns:
            Depth at position (positive value, e.g., 50m deep)
        """
        # Map to grid coordinates
        x_grid, y_grid = self.terrain_data.shape
        
        # Normalize to [0, 1]
        x_norm = np.clip((x - self.x_min) / (self.x_max - self.x_min), 0, 1)
        y_norm = np.clip((y - self.y_min) / (self.y_max - self.y_min), 0, 1)
        
        # Get grid indices
        x_idx = int((x_grid - 1) * x_norm)
        y_idx = int((y_grid - 1) * y_norm)
        
        # Ensure within bounds
        x_idx = min(x_idx, x_grid - 1)
        y_idx = min(y_idx, y_grid - 1)
        
        # Terrain is stored as depths, return as positive value
        # If terrain data is negative (depths stored as negative), negate it
        value = self.terrain_data[x_idx, y_idx]
        return -value if value < 0 else value
    
    def get_depth_field(self, resolution: float = 1.0) -> np.ndarray:
        """
        Get complete depth field at specified resolution.
        
        Args:
            resolution: Spatial resolution
            
        Returns:
            2D depth field array
        """
        from scipy.ndimage import zoom
        
        # Compute zoom factor
        target_x = int((self.x_max - self.x_min) / resolution)
        target_y = int((self.y_max - self.y_min) / resolution)
        
        current_x, current_y = self.terrain_data.shape
        zoom_factor = (target_x / current_x, target_y / current_y)
        
        # Resample terrain data
        resampled = zoom(self.terrain_data, zoom_factor, order=1)
        
        return -resampled  # Return positive depths
    
    def is_above_seafloor(self, x: float, y: float, z: float, margin: float = 1.0) -> bool:
        """
        Check if position is above seafloor.
        
        Args:
            x, y: Horizontal position
            z: Depth (negative value, e.g., -25 for 25m deep)
            margin: Safety margin above seafloor [m]
            
        Returns:
            True if above seafloor with margin
        """
        seafloor_depth = self.get_depth_at_position(x, y)
        vehicle_depth = -z  # Convert to positive depth
        
        return vehicle_depth < (seafloor_depth - margin)
    
    def get_clearance(self, x: float, y: float, z: float) -> float:
        """
        Get clearance above seafloor.
        
        Args:
            x, y: Horizontal position
            z: Depth (negative)
            
        Returns:
            Clearance in meters (negative if below seafloor)
        """
        seafloor_depth = self.get_depth_at_position(x, y)
        vehicle_depth = -z
        
        return seafloor_depth - vehicle_depth
    
    def visualize(self, save_path: Optional[str] = None) -> None:
        """
        Visualize terrain.
        
        Args:
            save_path: Path to save figure (optional)
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        # Create mesh grid
        x = np.linspace(self.x_min, self.x_max, self.terrain_data.shape[0])
        y = np.linspace(self.y_min, self.y_max, self.terrain_data.shape[1])
        X, Y = np.meshgrid(x, y)
        Z = -self.terrain_data  # Convert to positive depths
        
        # Plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.8)
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Depth (m)')
        ax.set_title('Seafloor Terrain')
        plt.colorbar(surf, label='Depth (m)')
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()


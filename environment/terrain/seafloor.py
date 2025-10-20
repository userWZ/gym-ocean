"""
Seafloor terrain model.

Refactored from objects/terrain.py with improvements.
"""

from typing import Optional, Tuple

import numpy as np
from pathlib import Path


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


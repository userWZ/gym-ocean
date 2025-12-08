"""
Coverage Map management for Area Coverage task.

Manages the grid-based coverage state, tracking which cells
have been covered by the AUV's sensor footprint.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CoverageMapConfig:
    """Configuration for coverage map."""
    # Area bounds [x_min, x_max, y_min, y_max] in meters
    bounds: Tuple[float, float, float, float] = (0.0, 100.0, 0.0, 100.0)
    
    # Grid resolution (cell size in meters)
    resolution: float = 5.0
    
    # Sensor detection radius in meters
    sensor_radius: float = 10.0
    
    # Whether sensor radius varies with depth/terrain
    variable_sensor_range: bool = False
    
    # Minimum sensor radius (when variable)
    min_sensor_radius: float = 5.0
    
    # Maximum sensor radius (when variable)
    max_sensor_radius: float = 15.0


class CoverageMap:
    """
    Grid-based coverage map for area coverage task.
    
    The map tracks which cells have been covered by the AUV's sensor.
    Cells can have states:
        - 0: Uncovered (free space)
        - 1: Covered
        - -1: Obstacle/No-go zone
    
    Example:
        config = CoverageMapConfig(
            bounds=(0, 100, 0, 100),
            resolution=5.0,
            sensor_radius=10.0
        )
        coverage_map = CoverageMap(config)
        
        # Update coverage at position
        new_cells = coverage_map.update(position=[50, 50, -10])
        
        # Get coverage statistics
        stats = coverage_map.get_statistics()
    """
    
    def __init__(self, config: Optional[CoverageMapConfig] = None):
        """
        Initialize coverage map.
        
        Args:
            config: Coverage map configuration
        """
        self.config = config or CoverageMapConfig()
        self._setup()
    
    def _setup(self) -> None:
        """Initialize grid and internal state."""
        x_min, x_max, y_min, y_max = self.config.bounds
        
        # Calculate grid dimensions
        self.nx = int(np.ceil((x_max - x_min) / self.config.resolution))
        self.ny = int(np.ceil((y_max - y_min) / self.config.resolution))
        
        # Initialize grid (0 = uncovered, 1 = covered, -1 = obstacle)
        self.grid = np.zeros((self.nx, self.ny), dtype=np.int8)
        
        # Track visit counts for each cell
        self.visit_counts = np.zeros((self.nx, self.ny), dtype=np.int32)
        
        # Statistics
        self.total_free_cells = self.nx * self.ny
        self.covered_cells = 0
        self.obstacle_cells = 0
        
        # History tracking
        self.coverage_history: List[float] = []
        self.position_history: List[np.ndarray] = []
    
    def reset(self, obstacles: Optional[List[Tuple[float, float, float]]] = None) -> None:
        """
        Reset the coverage map.
        
        Args:
            obstacles: List of obstacle positions [(x, y, radius), ...]
        """
        self.grid.fill(0)
        self.visit_counts.fill(0)
        self.covered_cells = 0
        self.obstacle_cells = 0
        self.coverage_history.clear()
        self.position_history.clear()
        
        # Add obstacles if provided
        if obstacles:
            for obs_x, obs_y, obs_radius in obstacles:
                self._mark_obstacle(obs_x, obs_y, obs_radius)
        
        # Update free cells count
        self.total_free_cells = np.sum(self.grid >= 0)
    
    def _mark_obstacle(self, x: float, y: float, radius: float) -> None:
        """Mark cells within obstacle radius as obstacles."""
        cells = self._get_cells_in_radius(x, y, radius)
        for i, j in cells:
            if self.grid[i, j] == 0:  # Only mark uncovered cells
                self.grid[i, j] = -1
                self.obstacle_cells += 1
    
    def _world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        x_min, _, y_min, _ = self.config.bounds
        i = int((x - x_min) / self.config.resolution)
        j = int((y - y_min) / self.config.resolution)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1)
    
    def _grid_to_world(self, i: int, j: int) -> Tuple[float, float]:
        """Convert grid indices to world coordinates (cell center)."""
        x_min, _, y_min, _ = self.config.bounds
        x = x_min + (i + 0.5) * self.config.resolution
        y = y_min + (j + 0.5) * self.config.resolution
        return x, y
    
    def _get_cells_in_radius(
        self, 
        x: float, 
        y: float, 
        radius: float
    ) -> List[Tuple[int, int]]:
        """Get all grid cells within radius of a position."""
        ci, cj = self._world_to_grid(x, y)
        
        # Calculate search range in grid cells
        cell_radius = int(np.ceil(radius / self.config.resolution))
        
        cells = []
        for di in range(-cell_radius, cell_radius + 1):
            for dj in range(-cell_radius, cell_radius + 1):
                ni, nj = ci + di, cj + dj
                
                # Check bounds
                if 0 <= ni < self.nx and 0 <= nj < self.ny:
                    # Check actual distance
                    cell_x, cell_y = self._grid_to_world(ni, nj)
                    dist = np.sqrt((cell_x - x) ** 2 + (cell_y - y) ** 2)
                    
                    if dist <= radius:
                        cells.append((ni, nj))
        
        return cells
    
    def get_sensor_radius(self, position: np.ndarray, depth: Optional[float] = None) -> float:
        """
        Get sensor detection radius at given position.
        
        Can be extended to model terrain-dependent sensor performance.
        
        Args:
            position: AUV position [x, y, z]
            depth: Optional explicit depth (uses position[2] if not provided)
        
        Returns:
            Sensor detection radius in meters
        """
        if not self.config.variable_sensor_range:
            return self.config.sensor_radius
        
        # Simple depth-based variation (can be extended for terrain)
        if depth is None:
            depth = abs(position[2]) if len(position) > 2 else 0.0
        
        # Deeper = worse sensor performance (simplified model)
        # Can be replaced with actual sonar equation model
        depth_factor = max(0.5, 1.0 - depth / 200.0)  # Degrades with depth
        
        radius = self.config.sensor_radius * depth_factor
        return np.clip(
            radius, 
            self.config.min_sensor_radius, 
            self.config.max_sensor_radius
        )
    
    def update(self, position: np.ndarray) -> Dict[str, Any]:
        """
        Update coverage map based on AUV position.
        
        Args:
            position: AUV position [x, y, z]
        
        Returns:
            Dictionary with coverage update info:
                - new_covered: Number of newly covered cells
                - revisited: Number of already covered cells
                - coverage_rate: Current coverage rate
                - position: The input position
        """
        x, y = position[0], position[1]
        
        # Get sensor radius (possibly terrain-dependent)
        sensor_radius = self.get_sensor_radius(position)
        
        # Get cells within sensor range
        cells = self._get_cells_in_radius(x, y, sensor_radius)
        
        new_covered = 0
        revisited = 0
        
        for i, j in cells:
            if self.grid[i, j] == 0:  # Uncovered -> Covered
                self.grid[i, j] = 1
                self.covered_cells += 1
                new_covered += 1
            elif self.grid[i, j] == 1:  # Already covered
                revisited += 1
            
            # Update visit count (except obstacles)
            if self.grid[i, j] >= 0:
                self.visit_counts[i, j] += 1
        
        # Update history
        coverage_rate = self.get_coverage_rate()
        self.coverage_history.append(coverage_rate)
        self.position_history.append(position.copy())
        
        return {
            'new_covered': new_covered,
            'revisited': revisited,
            'coverage_rate': coverage_rate,
            'sensor_radius': sensor_radius,
            'position': position,
        }
    
    def get_coverage_rate(self) -> float:
        """Get current coverage rate (0 to 1)."""
        if self.total_free_cells == 0:
            return 1.0
        return self.covered_cells / self.total_free_cells
    
    def get_uncovered_cells(self) -> List[Tuple[int, int]]:
        """Get list of uncovered cell indices."""
        uncovered = np.where(self.grid == 0)
        return list(zip(uncovered[0], uncovered[1]))
    
    def get_nearest_uncovered(self, position: np.ndarray) -> Optional[np.ndarray]:
        """
        Get world position of nearest uncovered cell.
        
        Args:
            position: Current AUV position [x, y, z]
        
        Returns:
            Position of nearest uncovered cell center, or None if fully covered
        """
        uncovered = self.get_uncovered_cells()
        
        if not uncovered:
            return None
        
        x, y = position[0], position[1]
        min_dist = float('inf')
        nearest = None
        
        for i, j in uncovered:
            cell_x, cell_y = self._grid_to_world(i, j)
            dist = np.sqrt((cell_x - x) ** 2 + (cell_y - y) ** 2)
            
            if dist < min_dist:
                min_dist = dist
                nearest = np.array([cell_x, cell_y])
        
        return nearest
    
    def get_uncovered_direction(self, position: np.ndarray) -> np.ndarray:
        """
        Get normalized direction vector towards nearest uncovered area.
        
        Args:
            position: Current AUV position
        
        Returns:
            Normalized direction vector [dx, dy], or [0, 0] if fully covered
        """
        nearest = self.get_nearest_uncovered(position)
        
        if nearest is None:
            return np.zeros(2)
        
        direction = nearest - position[:2]
        norm = np.linalg.norm(direction)
        
        if norm < 1e-6:
            return np.zeros(2)
        
        return direction / norm
    
    def get_local_coverage_map(
        self, 
        position: np.ndarray, 
        size: int = 11
    ) -> np.ndarray:
        """
        Get local coverage map centered at position.
        
        Args:
            position: AUV position [x, y, z]
            size: Size of local map (size x size cells)
        
        Returns:
            Local coverage grid (size x size), values in {-1, 0, 1}
            Cells outside bounds are marked as -1
        """
        ci, cj = self._world_to_grid(position[0], position[1])
        half_size = size // 2
        
        local_map = np.full((size, size), -1, dtype=np.int8)
        
        for di in range(-half_size, half_size + 1):
            for dj in range(-half_size, half_size + 1):
                ni, nj = ci + di, cj + dj
                li, lj = di + half_size, dj + half_size
                
                if 0 <= ni < self.nx and 0 <= nj < self.ny:
                    local_map[li, lj] = self.grid[ni, nj]
        
        return local_map
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive coverage statistics."""
        total_visits = np.sum(self.visit_counts)
        covered_mask = self.grid == 1
        
        return {
            'coverage_rate': self.get_coverage_rate(),
            'covered_cells': int(self.covered_cells),
            'total_free_cells': int(self.total_free_cells),
            'obstacle_cells': int(self.obstacle_cells),
            'uncovered_cells': int(self.total_free_cells - self.covered_cells),
            'total_visits': int(total_visits),
            'average_visits': float(total_visits / max(1, self.covered_cells)),
            'max_visits': int(np.max(self.visit_counts)),
            'revisit_ratio': float(
                (total_visits - self.covered_cells) / max(1, total_visits)
            ),
            'grid_shape': (self.nx, self.ny),
            'resolution': self.config.resolution,
        }
    
    def get_coverage_map_observation(self) -> np.ndarray:
        """
        Get full coverage map as observation.
        
        Returns:
            Normalized coverage map (0=uncovered, 1=covered, -1=obstacle)
        """
        return self.grid.astype(np.float32)
    
    def visualize(self) -> np.ndarray:
        """
        Generate visualization-ready RGB image of coverage map.
        
        Returns:
            RGB image array (H, W, 3) with values 0-255
        """
        # Color mapping
        colors = {
            -1: [128, 128, 128],  # Gray for obstacles
            0: [255, 255, 255],   # White for uncovered
            1: [0, 200, 0],       # Green for covered
        }
        
        img = np.zeros((self.nx, self.ny, 3), dtype=np.uint8)
        
        for val, color in colors.items():
            mask = self.grid == val
            img[mask] = color
        
        # Add position trajectory if available
        if self.position_history:
            for pos in self.position_history[-100:]:  # Last 100 positions
                i, j = self._world_to_grid(pos[0], pos[1])
                if 0 <= i < self.nx and 0 <= j < self.ny:
                    img[i, j] = [255, 0, 0]  # Red for trajectory
        
        return img

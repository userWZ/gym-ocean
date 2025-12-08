"""
Coverage Map management for Area Coverage task.

Manages the grid-based coverage state, tracking which cells
have been covered by the AUV's sensor footprint.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CoverageMapConfig:
    """Configuration for coverage map."""
    bounds: Tuple[float, float, float, float] = (0.0, 100.0, 0.0, 100.0)
    resolution: float = 5.0
    sensor_radius: float = 10.0
    variable_sensor_range: bool = False
    min_sensor_radius: float = 5.0
    max_sensor_radius: float = 15.0


class CoverageMap:
    """
    Grid-based coverage map for area coverage task.
    
    The map tracks which cells have been covered by the AUV's sensor.
    Cells can have states:
        - 0: Uncovered (free space)
        - 1: Covered
        - -1: Obstacle/No-go zone
    """
    
    def __init__(self, config: Optional[CoverageMapConfig] = None):
        """Initialize coverage map."""
        self.config = config or CoverageMapConfig()
        self._setup()
    
    def _setup(self) -> None:
        """Initialize grid and internal state."""
        x_min, x_max, y_min, y_max = self.config.bounds
        
        self.nx = int(np.ceil((x_max - x_min) / self.config.resolution))
        self.ny = int(np.ceil((y_max - y_min) / self.config.resolution))
        
        self.grid = np.zeros((self.nx, self.ny), dtype=np.int8)
        self.visit_counts = np.zeros((self.nx, self.ny), dtype=np.int32)
        
        self.total_free_cells = self.nx * self.ny
        self.covered_cells = 0
        self.obstacle_cells = 0
        
        self.coverage_history: List[float] = []
        self.position_history: List[np.ndarray] = []
    
    def reset(self, obstacles: Optional[List[Tuple[float, float, float]]] = None) -> None:
        """Reset the coverage map."""
        self.grid.fill(0)
        self.visit_counts.fill(0)
        self.covered_cells = 0
        self.obstacle_cells = 0
        self.coverage_history.clear()
        self.position_history.clear()
        
        if obstacles:
            for obs_x, obs_y, obs_radius in obstacles:
                self._mark_obstacle(obs_x, obs_y, obs_radius)
        
        self.total_free_cells = np.sum(self.grid >= 0)
    
    def _mark_obstacle(self, x: float, y: float, radius: float) -> None:
        """Mark cells within obstacle radius as obstacles."""
        cells = self._get_cells_in_radius(x, y, radius)
        for i, j in cells:
            if self.grid[i, j] == 0:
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
        
        cell_radius = int(np.ceil(radius / self.config.resolution))
        
        cells = []
        for di in range(-cell_radius, cell_radius + 1):
            for dj in range(-cell_radius, cell_radius + 1):
                ni, nj = ci + di, cj + dj
                
                if 0 <= ni < self.nx and 0 <= nj < self.ny:
                    cell_x, cell_y = self._grid_to_world(ni, nj)
                    dist = np.sqrt((cell_x - x) ** 2 + (cell_y - y) ** 2)
                    
                    if dist <= radius:
                        cells.append((ni, nj))
        
        return cells
    
    def get_sensor_radius(self, position: np.ndarray, depth: Optional[float] = None) -> float:
        """Get sensor detection radius at given position."""
        if not self.config.variable_sensor_range:
            return self.config.sensor_radius
        
        if depth is None:
            depth = abs(position[2]) if len(position) > 2 else 0.0
        
        depth_factor = max(0.5, 1.0 - depth / 200.0)
        
        radius = self.config.sensor_radius * depth_factor
        return np.clip(
            radius, 
            self.config.min_sensor_radius, 
            self.config.max_sensor_radius
        )
    
    def update(self, position: np.ndarray) -> Dict[str, Any]:
        """Update coverage map based on AUV position."""
        x, y = position[0], position[1]
        
        sensor_radius = self.get_sensor_radius(position)
        
        cells = self._get_cells_in_radius(x, y, sensor_radius)
        
        new_covered = 0
        revisited = 0
        
        for i, j in cells:
            if self.grid[i, j] == 0:
                self.grid[i, j] = 1
                self.covered_cells += 1
                new_covered += 1
            elif self.grid[i, j] == 1:
                revisited += 1
            
            if self.grid[i, j] >= 0:
                self.visit_counts[i, j] += 1
        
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
        """Get world position of nearest uncovered cell."""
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
        """Get normalized direction vector towards nearest uncovered area."""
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
        """Get local coverage map centered at position."""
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

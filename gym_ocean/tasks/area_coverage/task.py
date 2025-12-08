"""
Area Coverage Task.

Objective: Complete coverage of a designated area using AUV sensors.
Success: Achieve target coverage rate (e.g., 95%).
Failure: Collision, energy depletion, or leaving task bounds.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..base import PrimaryTask
from .coverage_map import CoverageMap, CoverageMapConfig


class AreaCoveragePrimaryTask(PrimaryTask):
    """
    Area coverage task for AUV.
    
    The AUV must navigate to cover a designated area using its onboard
    sensors. The task tracks which grid cells have been scanned and
    rewards efficient coverage with minimal revisits.
    
    Objective: Achieve complete (or near-complete) coverage of target area.
    Success: Coverage rate reaches target threshold.
    Failure: Collision, energy depletion, or excessive bounds violation.
    
    Configuration:
        - bounds: Area bounds [x_min, x_max, y_min, y_max]
        - resolution: Grid cell size in meters
        - sensor_radius: Sensor detection radius
        - target_coverage: Coverage rate threshold for success (default 0.95)
        - max_position_error: Maximum allowed distance from bounds
        - initial_energy: Starting energy budget
        - energy_cost_per_step: Energy consumed per timestep
    
    Example:
        task = AreaCoveragePrimaryTask({
            'bounds': (0, 100, 0, 100),
            'resolution': 5.0,
            'sensor_radius': 10.0,
            'target_coverage': 0.95,
        })
    """
    
    name = 'area_coverage'
    description = "Complete coverage of designated area"
    required_state_keys = ['position', 'collided']
    
    def _setup(self) -> None:
        # Coverage map configuration
        self.bounds: Tuple[float, float, float, float] = self.config.get(
            'bounds', (0.0, 100.0, 0.0, 100.0)
        )
        self.resolution: float = self.config.get('resolution', 5.0)
        self.sensor_radius: float = self.config.get('sensor_radius', 10.0)
        self.variable_sensor_range: bool = self.config.get('variable_sensor_range', False)
        
        # Success/Failure thresholds
        self.target_coverage: float = self.config.get('target_coverage', 0.95)
        self.max_bounds_violation: float = self.config.get('max_bounds_violation', 20.0)
        
        # Energy budget (optional constraint)
        self.use_energy_constraint: bool = self.config.get('use_energy_constraint', False)
        self.initial_energy: float = self.config.get('initial_energy', 1000.0)
        self.energy_cost_per_step: float = self.config.get('energy_cost_per_step', 1.0)
        self.energy_cost_per_meter: float = self.config.get('energy_cost_per_meter', 0.5)
        
        # Coverage milestones for bonus rewards
        self.coverage_milestones: List[float] = self.config.get(
            'coverage_milestones', [0.25, 0.50, 0.75, 0.90, 0.95]
        )
        
        # Initialize coverage map
        map_config = CoverageMapConfig(
            bounds=self.bounds,
            resolution=self.resolution,
            sensor_radius=self.sensor_radius,
            variable_sensor_range=self.variable_sensor_range,
        )
        self.coverage_map = CoverageMap(map_config)
        
        # Runtime state
        self.current_energy: float = self.initial_energy
        self.achieved_milestones: set = set()
        self.total_distance: float = 0.0
        self.last_position: Optional[np.ndarray] = None
        self.coverage_at_start: float = 0.0
    
    def _on_reset(
        self, 
        obstacles: Optional[List[Tuple[float, float, float]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Reset task state.
        
        Args:
            obstacles: Optional list of obstacles [(x, y, radius), ...]
            **kwargs: Additional reset parameters
        
        Returns:
            Task initialization info
        """
        # Reset coverage map
        self.coverage_map.reset(obstacles=obstacles)
        
        # Reset energy
        self.current_energy = self.config.get('initial_energy', self.initial_energy)
        
        # Reset tracking
        self.achieved_milestones.clear()
        self.total_distance = 0.0
        self.last_position = None
        self.coverage_at_start = 0.0
        
        return {
            'task_name': self.name,
            'bounds': self.bounds,
            'resolution': self.resolution,
            'sensor_radius': self.sensor_radius,
            'target_coverage': self.target_coverage,
            'grid_shape': (self.coverage_map.nx, self.coverage_map.ny),
            'total_free_cells': self.coverage_map.total_free_cells,
            'initial_energy': self.current_energy if self.use_energy_constraint else None,
        }
    
    def step(self, state: Dict[str, Any]) -> 'TaskStatus':
        """
        Process one step of the task.
        
        Updates coverage map and energy, then evaluates task status.
        """
        # Update coverage map
        position = state.get('position', np.zeros(3))
        self.coverage_map.update(position)
        
        # Update distance tracking
        if self.last_position is not None:
            step_distance = np.linalg.norm(position[:2] - self.last_position[:2])
            self.total_distance += step_distance
            
            # Update energy based on distance
            if self.use_energy_constraint:
                self.current_energy -= self.energy_cost_per_step
                self.current_energy -= self.energy_cost_per_meter * step_distance
        
        self.last_position = position.copy()
        
        # Check milestones
        current_coverage = self.coverage_map.get_coverage_rate()
        new_milestones = []
        for milestone in self.coverage_milestones:
            if milestone not in self.achieved_milestones and current_coverage >= milestone:
                self.achieved_milestones.add(milestone)
                new_milestones.append(milestone)
        
        # Store milestone info in state for reward computation
        state['new_milestones'] = new_milestones
        state['current_coverage'] = current_coverage
        
        # Call parent step (handles termination logic)
        return super().step(state)
    
    def is_success(self, state: Dict[str, Any]) -> bool:
        """Check if coverage target is reached."""
        current_coverage = self.coverage_map.get_coverage_rate()
        return current_coverage >= self.target_coverage
    
    def is_failure(self, state: Dict[str, Any]) -> bool:
        """Check for failure conditions."""
        # Collision
        if state.get('collided', False):
            return True
        
        # Seafloor collision
        if state.get('seafloor_collision', False):
            return True
        
        # Bounds violation
        position = state.get('position', np.zeros(3))
        if self._check_bounds_violation(position):
            return True
        
        # Energy depletion
        if self.use_energy_constraint and self.current_energy <= 0:
            return True
        
        return False
    
    def _check_bounds_violation(self, position: np.ndarray) -> bool:
        """Check if position is too far outside task bounds."""
        x, y = position[0], position[1]
        x_min, x_max, y_min, y_max = self.bounds
        
        # Calculate distance outside bounds
        dx = max(x_min - x, 0, x - x_max)
        dy = max(y_min - y, 0, y - y_max)
        violation_dist = np.sqrt(dx ** 2 + dy ** 2)
        
        return violation_dist > self.max_bounds_violation
    
    def get_progress(self, state: Dict[str, Any]) -> float:
        """Get task progress as coverage rate."""
        return self.coverage_map.get_coverage_rate()
    
    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Get comprehensive task information."""
        info = super().get_info(state)
        
        # Coverage statistics
        coverage_stats = self.coverage_map.get_statistics()
        info.update({
            'coverage_rate': coverage_stats['coverage_rate'],
            'covered_cells': coverage_stats['covered_cells'],
            'uncovered_cells': coverage_stats['uncovered_cells'],
            'total_free_cells': coverage_stats['total_free_cells'],
            'revisit_ratio': coverage_stats['revisit_ratio'],
            'average_visits': coverage_stats['average_visits'],
        })
        
        # Energy info
        if self.use_energy_constraint:
            info['current_energy'] = self.current_energy
            info['energy_ratio'] = self.current_energy / self.initial_energy
        
        # Distance traveled
        info['total_distance'] = self.total_distance
        
        # Achieved milestones
        info['achieved_milestones'] = list(self.achieved_milestones)
        
        # Efficiency metrics
        if coverage_stats['coverage_rate'] > 0:
            info['distance_per_coverage'] = (
                self.total_distance / coverage_stats['coverage_rate']
            )
        else:
            info['distance_per_coverage'] = 0.0
        
        # Nearest uncovered direction (for observation)
        position = state.get('position', np.zeros(3))
        uncovered_direction = self.coverage_map.get_uncovered_direction(position)
        info['uncovered_direction'] = uncovered_direction.tolist()
        
        # Distance to nearest uncovered
        nearest_uncovered = self.coverage_map.get_nearest_uncovered(position)
        if nearest_uncovered is not None:
            info['distance_to_uncovered'] = float(
                np.linalg.norm(nearest_uncovered - position[:2])
            )
        else:
            info['distance_to_uncovered'] = 0.0
        
        return info
    
    # ========== Helper methods for environment integration ==========
    
    def get_coverage_observation(self, position: np.ndarray, local_size: int = 11) -> Dict[str, np.ndarray]:
        """
        Get coverage-related observations for the agent.
        
        Args:
            position: Current AUV position
            local_size: Size of local coverage map
        
        Returns:
            Dictionary of observation arrays:
                - local_coverage: Local coverage map (local_size x local_size)
                - uncovered_direction: Direction to nearest uncovered area
                - coverage_rate: Current coverage rate (scalar)
        """
        local_map = self.coverage_map.get_local_coverage_map(position, local_size)
        uncovered_dir = self.coverage_map.get_uncovered_direction(position)
        coverage_rate = self.coverage_map.get_coverage_rate()
        
        return {
            'local_coverage': local_map.astype(np.float32),
            'uncovered_direction': uncovered_dir.astype(np.float32),
            'coverage_rate': np.array([coverage_rate], dtype=np.float32),
        }
    
    def get_last_coverage_update(self) -> Dict[str, Any]:
        """Get information about the last coverage update."""
        if not self.coverage_map.coverage_history:
            return {
                'new_covered': 0,
                'revisited': 0,
                'coverage_rate': 0.0,
            }
        
        current_coverage = self.coverage_map.get_coverage_rate()
        prev_coverage = (
            self.coverage_map.coverage_history[-2] 
            if len(self.coverage_map.coverage_history) > 1 
            else 0.0
        )
        
        # Estimate new covered cells
        coverage_gain = current_coverage - prev_coverage
        new_covered = int(coverage_gain * self.coverage_map.total_free_cells)
        
        return {
            'new_covered': max(0, new_covered),
            'coverage_gain': coverage_gain,
            'coverage_rate': current_coverage,
        }

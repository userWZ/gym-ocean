"""
Waypoint management module.

Tracks progress through waypoint sequences.
"""

from typing import List, Optional

import numpy as np


class WaypointManager:
    """
    Manages waypoint sequences and progress tracking.
    
    Responsibilities:
    - Track current target waypoint
    - Detect waypoint passing
    - Compute completion metrics
    - Manage waypoint acceptance radius
    """
    
    def __init__(
        self,
        waypoints: np.ndarray,
        acceptance_radius: float = 5.0
    ):
        """
        Initialize waypoint manager.
        
        Args:
            waypoints: Nx3 array of waypoint positions
            acceptance_radius: Radius for waypoint acceptance (meters)
        """
        self.waypoints = np.array(waypoints)
        self.acceptance_radius = acceptance_radius
        
        self.n_waypoints = len(waypoints)
        self.current_waypoint_index = 0
        self.waypoints_passed = []
        
    def reset(self, waypoints: Optional[np.ndarray] = None) -> None:
        """
        Reset waypoint manager.
        
        Args:
            waypoints: New waypoint sequence (optional)
        """
        if waypoints is not None:
            self.waypoints = np.array(waypoints)
            self.n_waypoints = len(waypoints)
        
        self.current_waypoint_index = 0
        self.waypoints_passed = []
    
    def update(
        self,
        vehicle_position: np.ndarray,
        path_progress: Optional[float] = None
    ) -> dict:
        """
        Update waypoint tracking.
        
        Args:
            vehicle_position: Current vehicle position [x, y, z]
            path_progress: Optional progress parameter along path
            
        Returns:
            Dictionary with waypoint information
        """
        # Check if current waypoint is reached
        if self.current_waypoint_index < self.n_waypoints:
            target_waypoint = self.waypoints[self.current_waypoint_index]
            distance_to_waypoint = np.linalg.norm(vehicle_position - target_waypoint)
            
            if distance_to_waypoint < self.acceptance_radius:
                # Waypoint reached
                self.waypoints_passed.append(self.current_waypoint_index)
                self.current_waypoint_index += 1
        
        # Check completion
        all_waypoints_reached = self.current_waypoint_index >= self.n_waypoints
        
        return {
            'current_waypoint': self.current_waypoint_index,
            'waypoints_passed': len(self.waypoints_passed),
            'total_waypoints': self.n_waypoints,
            'all_reached': all_waypoints_reached,
            'completion_ratio': len(self.waypoints_passed) / max(1, self.n_waypoints),
        }
    
    def get_current_waypoint(self) -> Optional[np.ndarray]:
        """
        Get current target waypoint.
        
        Returns:
            Target waypoint position or None if all reached
        """
        if self.current_waypoint_index < self.n_waypoints:
            return self.waypoints[self.current_waypoint_index]
        return None
    
    def get_next_waypoint(self) -> Optional[np.ndarray]:
        """
        Get next waypoint after current target.
        
        Returns:
            Next waypoint position or None if not available
        """
        next_index = self.current_waypoint_index + 1
        if next_index < self.n_waypoints:
            return self.waypoints[next_index]
        return None
    
    def get_distance_to_goal(self, vehicle_position: np.ndarray) -> float:
        """
        Get straight-line distance to final waypoint.
        
        Args:
            vehicle_position: Current vehicle position
            
        Returns:
            Distance to final waypoint
        """
        if self.n_waypoints > 0:
            final_waypoint = self.waypoints[-1]
            return np.linalg.norm(vehicle_position - final_waypoint)
        return 0.0
    
    def is_near_goal(self, vehicle_position: np.ndarray) -> bool:
        """
        Check if vehicle is near final waypoint.
        
        Args:
            vehicle_position: Current vehicle position
            
        Returns:
            True if within acceptance radius of final waypoint
        """
        distance = self.get_distance_to_goal(vehicle_position)
        return distance < self.acceptance_radius


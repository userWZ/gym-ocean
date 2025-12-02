"""
Collision detection utilities for the environment.

Provides simple geometric collision detection for vehicles, obstacles, and terrain.
"""

from typing import Any, Dict, List, Optional

import numpy as np


class CollisionDetector:
    """
    Collision detection utility.
    
    Uses simple sphere-sphere collision detection for obstacles,
    and depth check for seafloor collision.
    """
    
    def __init__(self, vehicle_radius: float = 1.0):
        """
        Initialize collision detector.
        
        Args:
            vehicle_radius: Safety radius for vehicle collision detection (m)
        """
        self.vehicle_radius = vehicle_radius
    
    def check_collisions(
        self,
        vehicle_state: np.ndarray,
        obstacles: List[Any],
        terrain: Any = None
    ) -> Dict[str, Any]:
        """
        Check for collisions with obstacles and seafloor.

        Args:
            vehicle_state: Current vehicle state (first 3 elements are position)
            obstacles: List of obstacle objects with 'position' and 'radius' attributes
            terrain: Terrain object with get_clearance() method (optional)

        Returns:
            Collision information dictionary containing:
                - collided: bool - Whether any collision occurred
                - obstacle_id: int or None - ID of collided obstacle
                - contact_point: np.ndarray or None - Point of contact
                - penetration_depth: float - Maximum penetration depth
                - closest_distance: float - Closest distance to any obstacle
                - seafloor_collision: bool - Whether seafloor collision occurred
                - seafloor_clearance: float - Distance to seafloor
        """
        # Extract vehicle position (first 3 elements of state)
        vehicle_position = vehicle_state[:3]

        collision_info = {
            'collided': False,
            'obstacle_id': None,
            'contact_point': None,
            'penetration_depth': 0.0,
            'closest_distance': float('inf'),
            'seafloor_collision': False,
            'seafloor_clearance': float('inf'),
        }

        # Check seafloor collision
        if terrain is not None:
            x, y, z = vehicle_position
            seafloor_clearance = terrain.get_clearance(x, y, z)
            collision_info['seafloor_clearance'] = seafloor_clearance

            if seafloor_clearance < self.vehicle_radius:
                collision_info['collided'] = True
                collision_info['seafloor_collision'] = True
                collision_info['penetration_depth'] = self.vehicle_radius - seafloor_clearance

        # Check each obstacle
        for idx, obstacle in enumerate(obstacles):
            # Skip obstacles without position attribute
            if not hasattr(obstacle, 'position'):
                continue

            obstacle_position = obstacle.position
            obstacle_radius = getattr(obstacle, 'radius', 1.0)

            # Compute distance
            distance_vec = vehicle_position - obstacle_position
            distance = np.linalg.norm(distance_vec)

            # Update closest distance
            if distance < collision_info['closest_distance']:
                collision_info['closest_distance'] = distance

            # Check collision
            collision_threshold = self.vehicle_radius + obstacle_radius
            if distance < collision_threshold:
                collision_info['collided'] = True
                collision_info['obstacle_id'] = idx
                collision_info['penetration_depth'] = max(
                    collision_info['penetration_depth'],
                    collision_threshold - distance
                )
                # Contact point (on the line between centers)
                if distance > 0:
                    direction = distance_vec / distance
                    collision_info['contact_point'] = vehicle_position - direction * self.vehicle_radius
                else:
                    collision_info['contact_point'] = vehicle_position
                break

        return collision_info


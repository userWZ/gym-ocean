"""
Physics engine interface for environment simulation.

Coordinates the physical simulation of vehicles, environment effects,
and interactions between components.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class PhysicsEngine(ABC):
    """
    Abstract base class for physics simulation engines.
    
    The physics engine is responsible for:
    - Coordinating vehicle dynamics simulation
    - Computing environmental effects (currents, waves, etc.)
    - Handling interactions (collisions, etc.)
    - Managing simulation time stepping
    
    This abstraction allows for different simulation backends
    (e.g., analytical models, multibody dynamics, external simulators).
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the physics engine.
        
        Args:
            config: Physics configuration dictionary
        """
        self.config = config
        self.dt = config.get('step_size', 0.1)
        self.time = 0.0
        
    @abstractmethod
    def reset(self) -> None:
        """Reset physics engine to initial state."""
        self.time = 0.0
    
    @abstractmethod
    def step(
        self,
        vehicle_state: np.ndarray,
        action: np.ndarray,
        environment_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute one physics timestep.
        
        Args:
            vehicle_state: Current vehicle state
            action: Control action
            environment_state: Current environment state
            
        Returns:
            Dictionary containing:
                - next_vehicle_state: Updated vehicle state
                - forces: Applied forces/moments
                - interactions: Collision/interaction information
        """
        pass
    
    @abstractmethod
    def compute_environmental_forces(
        self,
        vehicle_state: np.ndarray,
        environment_state: Dict[str, Any]
    ) -> np.ndarray:
        """
        Compute environmental forces acting on vehicle.
        
        Args:
            vehicle_state: Current vehicle state
            environment_state: Current environment state (currents, waves, etc.)
            
        Returns:
            6D force/moment vector in vehicle body frame
        """
        pass
    
    @abstractmethod
    def check_collisions(
        self,
        vehicle_state: np.ndarray,
        obstacles: List[Any]
    ) -> Dict[str, Any]:
        """
        Check for collisions between vehicle and obstacles.
        
        Args:
            vehicle_state: Current vehicle state
            obstacles: List of obstacle objects
            
        Returns:
            Dictionary with collision information:
                - collided: bool
                - obstacle_id: int or None
                - contact_point: np.ndarray or None
                - penetration_depth: float
        """
        pass
    
    def get_simulation_time(self) -> float:
        """Get current simulation time."""
        return self.time
    
    def set_timestep(self, dt: float) -> None:
        """
        Set simulation timestep.
        
        Args:
            dt: New timestep duration
        """
        self.dt = dt


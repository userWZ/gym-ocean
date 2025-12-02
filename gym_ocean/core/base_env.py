"""
Base environment abstract class for ocean navigation environments.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


class BaseOceanEnv(gym.Env, ABC):
    """
    Abstract base class for ocean navigation environments.
    
    This class defines the core interface that all ocean navigation environments
    must implement, following the Gymnasium API while providing domain-specific
    abstractions for underwater vehicle simulation.
    
    Key responsibilities:
    - Define the Gymnasium interface (reset, step, render, close)
    - Provide hooks for task-specific logic
    - Manage environment lifecycle
    - Coordinate between vehicle, physics, sensors, and tasks
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        config: Dict[str, Any],
        render_mode: Optional[str] = None
    ):
        """
        Initialize the base ocean environment.
        
        Args:
            config: Configuration dictionary containing environment parameters
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        
        # Core components (to be initialized by subclasses)
        self.vehicle = None
        self.physics_engine = None
        self.task = None
        
        # Episode state
        self._episode_step = 0
        self._episode_return = 0.0
        
        # Initialize renderer if render_mode is specified
        self.renderer = None
        if render_mode is not None:
            from ..utils.visualization.visualizer import AUVVisualizer
            self.renderer = AUVVisualizer(
                render_mode=render_mode,
                render_fps=self.metadata.get('render_fps', 10)
            )
        
    @abstractmethod
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options for environment reset
            
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        pass
    
    @abstractmethod
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep of the environment.
        
        Args:
            action: Action to execute
            
        Returns:
            observation: Next observation
            reward: Reward for the action
            terminated: Whether episode has terminated
            truncated: Whether episode was truncated
            info: Additional information dictionary
        """
        pass
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.

        Returns:
            rgb_array if render_mode is 'rgb_array', None otherwise
        """
        if self.renderer is None:
            return None

        # Update history data for visualization
        # Get last action from episode_manager if available
        action = None
        if hasattr(self, 'episode_manager') and self.episode_manager is not None:
            if hasattr(self.episode_manager, 'action_history') and len(self.episode_manager.action_history) > 0:
                action = self.episode_manager.action_history[-1]

        self.renderer.update(self, action)

        return self.renderer.render(self)
    
    def close(self) -> None:
        """Close the environment and cleanup resources."""
        if self.renderer is not None:
            self.renderer.close()
    
    @property
    def episode_step(self) -> int:
        """Get current episode step count."""
        return self._episode_step
    
    @property
    def episode_return(self) -> float:
        """Get cumulative episode return."""
        return self._episode_return


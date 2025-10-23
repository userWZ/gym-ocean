"""
Path following task implementation.

Rewards vehicle for accurately following a predefined path.
"""

from typing import Any, Dict

import numpy as np

from ...core.task import Task


class PathFollowingTask(Task):
    """
    Path following task.
    
    Objective: Follow a predefined 3D path with minimal cross-track error.
    
    Rewards:
    - High reward for small tracking errors
    - Progress reward for moving along path
    - Penalties for large deviations
    
    Success condition: Reach final waypoint
    Failure conditions: Excessive error, timeout, collision
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize path following task.
        
        Args:
            config: Task configuration including:
                - max_cross_track_error: Maximum allowed cross-track error
                - max_steps: Maximum episode length
                - progress_weight: Weight for progress reward
                - accuracy_weight: Weight for tracking accuracy
        """
        super().__init__(config)
        
        # Task parameters
        self.max_cross_track_error = config.get('max_cross_track_error', 20.0)
        self.max_steps = config.get('max_steps', 2000)
        self.progress_weight = config.get('progress_weight', 5.0)
        self.accuracy_weight = config.get('accuracy_weight', 2.0)
        self.completion_bonus = config.get('completion_bonus', 100.0)
        
        # Task state
        self.previous_progress = 0.0
        self.path_length = 0.0
        
    def reset(self, **kwargs) -> Dict[str, Any]:
        """Reset task state."""
        super().reset()
        self.previous_progress = 0.0
        self.path_length = kwargs.get('path_length', 100.0)
        
        return {
            'task_type': 'path_following',
            'path_length': self.path_length,
        }
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute path following reward.
        
        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary
            
        Returns:
            Reward value
        """
        # Extract tracking errors from next state
        cross_track_error = next_state.get('cross_track_error', 0.0)
        heading_error = next_state.get('heading_error', 0.0)
        pitch_error = next_state.get('pitch_error', 0.0)
        progress = next_state.get('progress', 0.0)
        
        # Progress reward
        progress_delta = progress - self.previous_progress
        self.previous_progress = progress
        progress_reward = self.progress_weight * progress_delta
        
        # Tracking accuracy reward (negative of squared errors)
        accuracy_reward = -self.accuracy_weight * (
            (cross_track_error / self.max_cross_track_error) ** 2 +
            (heading_error / np.pi) ** 2 +
            (pitch_error / np.pi) ** 2
        )
        
        # Total reward
        total_reward = progress_reward + accuracy_reward
        
        return total_reward
    
    def is_terminated(self, state: Dict[str, Any]) -> bool:
        """
        Check if path following is successfully completed.
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if reached goal
        """
        # Check if reached final waypoint
        reached_goal = state.get('reached_goal', False)
        return reached_goal
    
    def is_truncated(self, state: Dict[str, Any]) -> bool:
        """
        Check if episode should be truncated.
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if should truncate
        """
        # Timeout
        if self._step_count >= self.max_steps:
            return True
        
        # Excessive tracking error
        cross_track_error = abs(state.get('cross_track_error', 0.0))
        if cross_track_error > self.max_cross_track_error:
            return True
        
        # Collision
        if state.get('collided', False):
            return True
        
        return False
    
    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Get task-specific information."""
        base_info = super().get_info(state)
        
        base_info.update({
            'progress': self.previous_progress,
            'path_completion': self.previous_progress / max(1, self.path_length),
        })
        
        return base_info


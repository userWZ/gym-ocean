"""
Obstacle avoidance task implementation.

Rewards vehicle for navigating while avoiding obstacles.
"""

from typing import Any, Dict

import numpy as np

from ...core.task import Task


class ObstacleAvoidanceTask(Task):
    """
    Obstacle avoidance task.
    
    Objective: Navigate to goal while avoiding obstacles.
    
    Rewards:
    - High reward for progress toward goal
    - Penalties for proximity to obstacles
    - Large penalty for collision
    
    Success condition: Reach goal without collision
    Failure conditions: Collision, timeout
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize obstacle avoidance task.
        
        Args:
            config: Task configuration including:
                - safety_distance: Minimum safe distance from obstacles
                - collision_penalty: Penalty for collision
                - proximity_penalty_weight: Weight for proximity penalties
                - goal_reward_weight: Weight for goal approach reward
        """
        super().__init__(config)
        
        # Task parameters
        self.safety_distance = config.get('safety_distance', 3.0)
        self.collision_penalty = config.get('collision_penalty', -100.0)
        self.proximity_penalty_weight = config.get('proximity_penalty_weight', 1.0)
        self.goal_reward_weight = config.get('goal_reward_weight', 5.0)
        self.max_steps = config.get('max_steps', 2000)
        
        # Task state
        self.previous_goal_distance = None
        
    def reset(self, **kwargs) -> Dict[str, Any]:
        """Reset task state."""
        super().reset()
        self.previous_goal_distance = None
        
        return {
            'task_type': 'obstacle_avoidance',
        }
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute obstacle avoidance reward.
        
        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary
            
        Returns:
            Reward value
        """
        reward = 0.0
        
        # Collision penalty
        if next_state.get('collided', False):
            return self.collision_penalty
        
        # Proximity penalty (based on closest obstacle)
        closest_obstacle_distance = next_state.get('closest_obstacle_distance', float('inf'))
        if closest_obstacle_distance < self.safety_distance:
            # Exponential penalty as getting closer
            proximity_penalty = -self.proximity_penalty_weight * np.exp(
                -(closest_obstacle_distance / self.safety_distance)
            )
            reward += proximity_penalty
        
        # Goal approach reward
        goal_distance = next_state.get('goal_distance', 0.0)
        if self.previous_goal_distance is not None:
            distance_improvement = self.previous_goal_distance - goal_distance
            reward += self.goal_reward_weight * distance_improvement
        self.previous_goal_distance = goal_distance
        
        return reward
    
    def is_terminated(self, state: Dict[str, Any]) -> bool:
        """
        Check if successfully reached goal.
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if reached goal
        """
        return state.get('reached_goal', False)
    
    def is_truncated(self, state: Dict[str, Any]) -> bool:
        """
        Check if episode should be truncated.
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if should truncate
        """
        # Collision
        if state.get('collided', False):
            return True
        
        # Timeout
        if self._step_count >= self.max_steps:
            return True
        
        return False
    
    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Get task-specific information."""
        base_info = super().get_info(state)
        
        base_info.update({
            'goal_distance': self.previous_goal_distance,
            'collided': state.get('collided', False),
        })
        
        return base_info


"""
Energy efficiency task implementation.

Rewards vehicle for completing mission with minimal energy consumption.
"""

from typing import Any, Dict

import numpy as np

from ...core.task import Task


class EnergyEfficiencyTask(Task):
    """
    Energy efficiency task.
    
    Objective: Complete navigation task while minimizing energy consumption.
    
    Rewards:
    - Progress toward goal
    - Penalties for energy consumption
    - Bonus for efficient completion
    
    Success condition: Reach goal
    Failure conditions: Timeout, excessive energy use, collision
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize energy efficiency task.
        
        Args:
            config: Task configuration including:
                - energy_budget: Maximum allowed energy (Joules)
                - energy_penalty_weight: Weight for energy penalties
                - progress_weight: Weight for progress rewards
                - efficiency_bonus: Bonus for efficient completion
        """
        super().__init__(config)
        
        # Task parameters
        self.energy_budget = config.get('energy_budget', 1000.0)  # Joules
        self.energy_penalty_weight = config.get('energy_penalty_weight', 0.1)
        self.progress_weight = config.get('progress_weight', 5.0)
        self.efficiency_bonus = config.get('efficiency_bonus', 50.0)
        self.max_steps = config.get('max_steps', 2000)
        
        # Task state
        self.previous_progress = 0.0
        self.total_energy_used = 0.0
        self.path_length = 0.0
        
    def reset(self, **kwargs) -> Dict[str, Any]:
        """Reset task state."""
        super().reset()
        self.previous_progress = 0.0
        self.total_energy_used = 0.0
        self.path_length = kwargs.get('path_length', 100.0)
        
        return {
            'task_type': 'energy_efficiency',
            'energy_budget': self.energy_budget,
        }
    
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute energy efficiency reward.
        
        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary
            
        Returns:
            Reward value
        """
        # Progress reward
        progress = next_state.get('progress', 0.0)
        progress_delta = progress - self.previous_progress
        self.previous_progress = progress
        progress_reward = self.progress_weight * progress_delta
        
        # Energy penalty
        energy_consumed = next_state.get('energy_step', 0.0)
        self.total_energy_used += energy_consumed
        energy_penalty = -self.energy_penalty_weight * energy_consumed
        
        # Total reward
        total_reward = progress_reward + energy_penalty
        
        # Efficiency bonus if task completed
        if next_state.get('reached_goal', False):
            # Bonus inversely proportional to energy used
            efficiency_ratio = 1.0 - (self.total_energy_used / self.energy_budget)
            efficiency_ratio = np.clip(efficiency_ratio, 0.0, 1.0)
            total_reward += self.efficiency_bonus * efficiency_ratio
        
        return total_reward
    
    def is_terminated(self, state: Dict[str, Any]) -> bool:
        """
        Check if task is successfully completed.
        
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
        # Exceeded energy budget
        if self.total_energy_used > self.energy_budget:
            return True
        
        # Timeout
        if self._step_count >= self.max_steps:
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
            'total_energy_used': self.total_energy_used,
            'energy_remaining': self.energy_budget - self.total_energy_used,
            'energy_efficiency': self.previous_progress / max(1, self.total_energy_used),
        })
        
        return base_info


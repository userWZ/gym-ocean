"""
Task abstraction using Strategy pattern.

Tasks define the objectives, reward functions, and termination conditions
for different navigation scenarios.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class TaskResult:
    """
    Result of task evaluation for a single step.
    
    Attributes:
        reward: Immediate reward value
        terminated: Whether task is successfully completed
        truncated: Whether task should be truncated (failure/timeout)
        info: Additional information about task state
    """
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any]


class Task(ABC):
    """
    Abstract base class for navigation tasks.
    
    Tasks encapsulate the goal-specific logic including:
    - Reward computation
    - Success/failure conditions
    - Task-specific observations
    - Performance metrics
    
    This uses the Strategy pattern to allow different task types
    to be used with the same environment infrastructure.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the task.
        
        Args:
            config: Task-specific configuration dictionary
        """
        self.config = config
        self.name = self.__class__.__name__
        
        # Task state
        self._is_active = False
        self._step_count = 0
        self._cumulative_reward = 0.0
        
    @abstractmethod
    def reset(self, **kwargs) -> Dict[str, Any]:
        """
        Reset task to initial state.
        
        Returns:
            Task-specific initialization info
        """
        self._is_active = True
        self._step_count = 0
        self._cumulative_reward = 0.0
        return {}
    
    @abstractmethod
    def compute_reward(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute reward for a state transition.
        
        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary
            
        Returns:
            Reward value
        """
        pass
    
    @abstractmethod
    def is_terminated(self, state: Dict[str, Any]) -> bool:
        """
        Check if task is successfully completed.
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if task is successfully terminated
        """
        pass
    
    @abstractmethod
    def is_truncated(self, state: Dict[str, Any]) -> bool:
        """
        Check if task should be truncated (failure/timeout).
        
        Args:
            state: Current state dictionary
            
        Returns:
            True if task should be truncated
        """
        pass
    
    def step(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> TaskResult:
        """
        Evaluate task for a single step.
        
        Args:
            state: Current state dictionary
            action: Action taken
            next_state: Resulting state dictionary
            
        Returns:
            TaskResult containing reward and termination info
        """
        self._step_count += 1
        
        # Compute reward
        reward = self.compute_reward(state, action, next_state)
        self._cumulative_reward += reward
        
        # Check termination conditions
        terminated = self.is_terminated(next_state)
        truncated = self.is_truncated(next_state)
        
        # Gather task info
        info = self.get_info(next_state)
        
        if terminated or truncated:
            self._is_active = False
        
        return TaskResult(
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info
        )
    
    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get task-specific information for logging/debugging.
        
        Args:
            state: Current state dictionary
            
        Returns:
            Information dictionary
        """
        return {
            'task_name': self.name,
            'step_count': self._step_count,
            'cumulative_reward': self._cumulative_reward,
            'is_active': self._is_active,
        }
    
    @property
    def is_active(self) -> bool:
        """Check if task is currently active."""
        return self._is_active
    
    @property
    def step_count(self) -> int:
        """Get number of steps taken in current episode."""
        return self._step_count
    
    @property
    def cumulative_reward(self) -> float:
        """Get cumulative reward for current episode."""
        return self._cumulative_reward


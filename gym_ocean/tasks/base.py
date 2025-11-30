"""
Primary Task base abstraction for gym-ocean environments.

Primary tasks define the core objective and termination conditions,
separate from reward computation which is handled by RewardComponents.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class TaskStatus:
    """Status of task evaluation for a single step."""
    terminated: bool  # Task successfully completed
    truncated: bool   # Task failed or timed out
    success: bool     # Whether termination was successful
    progress: float   # Progress towards goal [0, 1]
    info: Dict[str, Any]  # Additional task-specific info


class PrimaryTask(ABC):
    """
    Abstract base class for primary navigation tasks.

    Primary tasks define:
    - What the agent is trying to achieve (objective)
    - When the task is successfully completed (termination)
    - When the task has failed (truncation)
    - Progress measurement

    Reward computation is NOT part of PrimaryTask - that's handled
    by RewardComponents which can be flexibly combined.

    Example:
        class PathFollowingTask(PrimaryTask):
            name = 'path_following'

            def is_success(self, state):
                return state.get('reached_goal', False)

            def is_failure(self, state):
                return state.get('collided', False)
    """

    # Task identifier
    name: str = "base_task"

    # Human-readable description
    description: str = "Base primary task"

    # Required state keys for this task
    required_state_keys: List[str] = []

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the task.

        Args:
            config: Task-specific configuration
        """
        self.config = config or {}
        self._step_count = 0
        self._is_active = False

        # Common configuration
        self.max_steps = self.config.get('max_steps', 2000)

        # Setup hook for subclasses
        self._setup()

    def _setup(self) -> None:
        """
        Setup hook for subclasses.
        Override this instead of __init__ for custom initialization.
        """
        pass

    def reset(self, **kwargs) -> Dict[str, Any]:
        """
        Reset task to initial state.

        Args:
            **kwargs: Task-specific reset parameters

        Returns:
            Task initialization info
        """
        self._step_count = 0
        self._is_active = True
        return self._on_reset(**kwargs)

    def _on_reset(self, **kwargs) -> Dict[str, Any]:
        """
        Hook for subclass-specific reset logic.
        Override this in subclasses.
        """
        return {'task_name': self.name}

    def step(self, state: Dict[str, Any]) -> TaskStatus:
        """
        Evaluate task status for current state.

        Args:
            state: Current environment state

        Returns:
            TaskStatus with termination info
        """
        self._step_count += 1

        # Check termination conditions
        success = self.is_success(state)
        failure = self.is_failure(state)
        timeout = self._step_count >= self.max_steps

        terminated = success
        truncated = failure or timeout

        if terminated or truncated:
            self._is_active = False

        # Get progress
        progress = self.get_progress(state)

        # Get additional info
        info = self.get_info(state)
        info['success'] = success
        info['failure'] = failure
        info['timeout'] = timeout

        return TaskStatus(
            terminated=terminated,
            truncated=truncated,
            success=success,
            progress=progress,
            info=info
        )

    @abstractmethod
    def is_success(self, state: Dict[str, Any]) -> bool:
        """
        Check if task is successfully completed.

        Args:
            state: Current environment state

        Returns:
            True if task objective is achieved
        """
        pass

    @abstractmethod
    def is_failure(self, state: Dict[str, Any]) -> bool:
        """
        Check if task has failed (requires truncation).

        Args:
            state: Current environment state

        Returns:
            True if task has failed
        """
        pass

    def get_progress(self, state: Dict[str, Any]) -> float:
        """
        Get task progress as a value between 0 and 1.

        Args:
            state: Current environment state

        Returns:
            Progress value in [0, 1]
        """
        return 0.0

    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get task-specific information.

        Args:
            state: Current environment state

        Returns:
            Information dictionary
        """
        return {
            'task_name': self.name,
            'step_count': self._step_count,
            'is_active': self._is_active,
        }

    @property
    def is_active(self) -> bool:
        """Check if task is currently active."""
        return self._is_active

    @property
    def step_count(self) -> int:
        """Get current step count."""
        return self._step_count

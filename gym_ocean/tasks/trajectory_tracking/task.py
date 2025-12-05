"""
Trajectory Tracking Task.

Objective: Follow a time-parameterized trajectory.
Success: Complete the trajectory within time.
Failure: Excessive tracking error or collision.
"""

from typing import Any, Dict

import numpy as np

from ..base import PrimaryTask


class TrajectoryTrackingPrimaryTask(PrimaryTask):
    """
    Trajectory tracking task.

    Objective: Follow a time-parameterized trajectory.
    Success: Complete the trajectory within time.
    Failure: Excessive tracking error or collision.
    """

    name = 'trajectory_tracking'
    description = "Follow a time-parameterized trajectory"
    required_state_keys = ['position_error', 'trajectory_complete', 'collided']

    def _setup(self) -> None:
        self.max_position_error = self.config.get('max_position_error', 10.0)
        self.trajectory_duration = 0.0

    def _on_reset(self, **kwargs) -> Dict[str, Any]:
        self.trajectory_duration = kwargs.get('trajectory_duration', 100.0)
        return {
            'task_name': self.name,
            'trajectory_duration': self.trajectory_duration,
        }

    def is_success(self, state: Dict[str, Any]) -> bool:
        return state.get('trajectory_complete', False)

    def is_failure(self, state: Dict[str, Any]) -> bool:
        if state.get('collided', False):
            return True

        # Excessive tracking error
        error = state.get('position_error', 0.0)
        if isinstance(error, np.ndarray):
            error = np.linalg.norm(error)
        if error > self.max_position_error:
            return True

        return False

    def get_progress(self, state: Dict[str, Any]) -> float:
        time_progress = state.get('time_progress', 0.0)
        if self.trajectory_duration <= 0:
            return 0.0
        return min(time_progress / self.trajectory_duration, 1.0)

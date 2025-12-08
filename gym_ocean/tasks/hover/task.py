"""
Hover (Station-Keeping) Task.

Objective: Maintain position at a target point.
Success: Stay within tolerance for required duration.
Failure: Exceed maximum position error or collision.
"""

from typing import Any, Dict, Optional

import numpy as np

from ..base import PrimaryTask


class HoverPrimaryTask(PrimaryTask):
    """
    Hover (station-keeping) task.

    Objective: Maintain position at a target point.
    Success: Stay within tolerance for required duration.
    Failure: Exceed maximum position error or collision.
    """

    name = 'hover'
    description = "Maintain position at target point"
    required_state_keys = ['position', 'collided']

    def _setup(self) -> None:
        self.position_tolerance = self.config.get('position_tolerance', 1.0)
        self.hold_duration = self.config.get('hold_duration', 100)
        self.max_position_error = self.config.get('max_position_error', 20.0)

        self.target_position: Optional[np.ndarray] = None
        self.consecutive_stable_steps = 0

    def _on_reset(self, **kwargs) -> Dict[str, Any]:
        self.target_position = kwargs.get('target_position', None)
        if self.target_position is not None:
            self.target_position = np.asarray(self.target_position)
        self.consecutive_stable_steps = 0

        return {
            'task_name': self.name,
            'target_position': self.target_position.tolist() if self.target_position is not None else None,
            'position_tolerance': self.position_tolerance,
            'hold_duration': self.hold_duration,
        }

    def is_success(self, state: Dict[str, Any]) -> bool:
        # Update stability counter
        if self._is_stable(state):
            self.consecutive_stable_steps += 1
        else:
            self.consecutive_stable_steps = 0

        return self.consecutive_stable_steps >= self.hold_duration

    def is_failure(self, state: Dict[str, Any]) -> bool:
        if state.get('collided', False):
            return True

        if state.get('seafloor_collision', False):
            return True

        # Excessive position error
        if self.target_position is not None:
            position = state.get('position', np.zeros(3))
            error = np.linalg.norm(position - self.target_position)
            if error > self.max_position_error:
                return True

        return False

    def _is_stable(self, state: Dict[str, Any]) -> bool:
        """Check if currently within tolerance."""
        if self.target_position is None:
            return False

        position = state.get('position', np.zeros(3))
        error = np.linalg.norm(position - self.target_position)
        return error <= self.position_tolerance

    def get_progress(self, state: Dict[str, Any]) -> float:
        return min(self.consecutive_stable_steps / self.hold_duration, 1.0)

    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        info = super().get_info(state)

        position_error = 0.0
        if self.target_position is not None:
            position = state.get('position', np.zeros(3))
            position_error = np.linalg.norm(position - self.target_position)

        info['position_error'] = position_error
        info['consecutive_stable_steps'] = self.consecutive_stable_steps
        info['stability_progress'] = min(self.consecutive_stable_steps / self.hold_duration, 1.0)
        info['target_position'] = self.target_position.tolist() if self.target_position is not None else None

        return info

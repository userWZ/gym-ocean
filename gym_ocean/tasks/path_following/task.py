"""
Path Following Task.

Objective: Follow a predefined path and reach the goal.
Success: Reach the final waypoint.
Failure: Collision or excessive deviation.
"""

from typing import Any, Dict

from ..base import PrimaryTask


class PathFollowingPrimaryTask(PrimaryTask):
    """
    Path following task.

    Objective: Follow a predefined path and reach the goal.
    Success: Reach the final waypoint.
    Failure: Collision or excessive deviation.
    """

    name = 'path_following'
    description = "Follow a path and reach the goal"
    required_state_keys = ['reached_goal', 'collided', 'progress', 'cross_track_error']

    def _setup(self) -> None:
        self.max_cross_track_error = self.config.get('max_cross_track_error', 20.0)
        self.path_length = 0.0

    def _on_reset(self, **kwargs) -> Dict[str, Any]:
        self.path_length = kwargs.get('path_length', 100.0)
        return {
            'task_name': self.name,
            'path_length': self.path_length,
        }

    def is_success(self, state: Dict[str, Any]) -> bool:
        return state.get('reached_goal', False)

    def is_failure(self, state: Dict[str, Any]) -> bool:
        # Collision
        if state.get('collided', False):
            return True

        # Seafloor collision
        if state.get('seafloor_collision', False):
            return True

        # Excessive cross-track error
        cte = abs(state.get('cross_track_error', 0.0))
        if cte > self.max_cross_track_error:
            return True

        return False

    def get_progress(self, state: Dict[str, Any]) -> float:
        if self.path_length <= 0:
            return 0.0
        progress = state.get('progress', 0.0)
        return min(progress / self.path_length, 1.0)

    def get_info(self, state: Dict[str, Any]) -> Dict[str, Any]:
        info = super().get_info(state)
        info['cross_track_error'] = state.get('cross_track_error', 0.0)
        info['path_progress'] = state.get('progress', 0.0)
        info['path_length'] = self.path_length
        return info

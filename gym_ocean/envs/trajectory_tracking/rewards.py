from __future__ import annotations

from typing import Any, Dict

import numpy as np


class TrajectoryTrackingReward:
    """轨迹跟踪任务奖励。"""

    def __init__(self, weights: Dict[str, float], max_position_error: float):
        self.weights = weights
        self.max_position_error = max_position_error

    def reset(self) -> None:
        return None

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        position_error = state_dict.get('position_error', np.zeros(3))
        pos_norm = np.linalg.norm(position_error) if isinstance(position_error, np.ndarray) else position_error
        r_position = w['position'] * pos_norm / self.max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity_error = state_dict.get('velocity_error', np.zeros(3))
        vel_norm = np.linalg.norm(velocity_error) if isinstance(velocity_error, np.ndarray) else velocity_error
        r_velocity = w['velocity'] * vel_norm
        reward += r_velocity
        info['r_velocity'] = r_velocity

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if state_dict.get('trajectory_complete', False):
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info

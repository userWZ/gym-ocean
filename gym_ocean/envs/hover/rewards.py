from __future__ import annotations

from typing import Any, Dict

import numpy as np


class HoverReward:
    """悬停任务的奖励计算。"""

    def __init__(self, weights: Dict[str, float], position_tolerance: float, hold_duration: int, max_position_error: float):
        self.weights = weights
        self.position_tolerance = position_tolerance
        self.hold_duration = hold_duration
        self.max_position_error = max_position_error

    def reset(self) -> None:
        """当前无内部状态需要重置。"""
        return None

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        position_error = state_dict.get('position_error', 0.0)
        r_position = w['position'] * position_error / self.max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity = state_dict.get('velocity', np.zeros(3))
        speed = np.linalg.norm(velocity)
        r_velocity = w['velocity'] * speed
        reward += r_velocity
        info['r_velocity'] = r_velocity

        is_stable = position_error <= self.position_tolerance
        if is_stable:
            reward += w['stable']
            info['r_stable'] = w['stable']

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        consecutive = state_dict.get('consecutive_stable_steps', 0)
        if consecutive >= self.hold_duration:
            reward += w['success']
            info['r_success'] = w['success']

        info['total'] = reward
        return reward, info

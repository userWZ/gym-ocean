from __future__ import annotations

from typing import Any, Dict

import numpy as np


class AreaCoverageReward:
    """区域覆盖任务的奖励计算。"""

    def __init__(self, weights: Dict[str, float], target_coverage: float):
        self.weights = weights
        self.target_coverage = target_coverage
        self._last_coverage = 0.0

    def reset(self) -> None:
        self._last_coverage = 0.0

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        current_coverage = state_dict.get('current_coverage', 0.0)
        delta_coverage = current_coverage - self._last_coverage
        r_coverage = w['coverage'] * delta_coverage * 10
        self._last_coverage = current_coverage
        reward += r_coverage
        info['r_coverage'] = r_coverage

        new_milestones = state_dict.get('new_milestones', [])
        if new_milestones:
            r_milestone = w['milestone'] * len(new_milestones)
            reward += r_milestone
            info['r_milestone'] = r_milestone

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if current_coverage >= self.target_coverage:
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info

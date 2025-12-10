from __future__ import annotations

from typing import Any, Dict

import numpy as np


class DockingReward:
    """对接任务的奖励计算。"""

    def __init__(
        self,
        weights: Dict[str, float],
        docking_distance_threshold: float,
        alignment_threshold: float,
        max_distance: float,
    ):
        self.weights = weights
        self.docking_distance_threshold = docking_distance_threshold
        self.alignment_threshold = alignment_threshold
        self.max_distance = max_distance
        self._last_distance = None

    def reset(self) -> None:
        self._last_distance = None

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        distance = state_dict.get('docking_distance', self.max_distance)
        alignment = state_dict.get('docking_alignment', np.pi)

        if self._last_distance is not None:
            delta = self._last_distance - distance
            r_distance = w['distance'] * delta
            reward += r_distance
            info['r_distance'] = r_distance
        self._last_distance = distance

        r_alignment = w['alignment'] * alignment / np.pi
        reward += r_alignment
        info['r_alignment'] = r_alignment

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if distance <= self.docking_distance_threshold and alignment <= self.alignment_threshold:
            reward += w['docked']
            info['r_docked'] = w['docked']

        info['total'] = reward
        return reward, info

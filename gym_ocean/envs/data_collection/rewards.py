from __future__ import annotations

from typing import Any, Dict

import numpy as np


class DataCollectionReward:
    """数据采集任务奖励。"""

    def __init__(
        self,
        weights: Dict[str, float],
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        border: np.ndarray,
        safe_dist: float,
        n_nodes: int,
        terrain=None,
    ):
        self.weights = weights
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.border = border
        self.safe_dist = safe_dist
        self.n_nodes = n_nodes
        self.terrain = terrain

    def update_bounds(
        self, x_min: float, x_max: float, y_min: float, y_max: float, border: np.ndarray
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.border = border

    def update_terrain(self, terrain):
        self.terrain = terrain

    def reset(self) -> None:
        return None

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        distance = state_dict.get("distance_to_target", 0.0)
        distance_ratio = distance / np.linalg.norm(self.border)
        r_distance = w["distance"] * distance_ratio
        reward += r_distance
        info["r_distance"] = r_distance

        if state_dict.get("collected", False):
            reward += w["collection"]
            info["r_collection"] = w["collection"]

        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            reward += w["collision"]
            info["r_collision"] = w["collision"]

        position = state_dict.get("position", np.zeros(3))
        boundary_penalty = self._calc_boundary_penalty(position)
        if boundary_penalty > 0:
            r_boundary = w["boundary"] * boundary_penalty
            reward += r_boundary
            info["r_boundary"] = r_boundary

        terrain_penalty = self._calc_terrain_penalty(position)
        if terrain_penalty > 0:
            r_terrain = w["terrain"] * terrain_penalty
            reward += r_terrain
            info["r_terrain"] = r_terrain

        energy = state_dict.get("energy_step", 0.0)
        r_energy = w["energy"] * energy
        reward += r_energy
        info["r_energy"] = r_energy

        overflow_count = state_dict.get("overflow_count", 0)
        if overflow_count > 0:
            r_overflow = w["overflow"] * (overflow_count / self.n_nodes)
            reward += r_overflow
            info["r_overflow"] = r_overflow

        info["total"] = reward
        return reward, info

    def _calc_boundary_penalty(self, position: np.ndarray) -> float:
        penalty = 0.0
        threshold = 1.5 * self.safe_dist

        x_dist = min(position[0] - self.x_min, self.x_max - position[0])
        if x_dist < threshold:
            penalty += (threshold - x_dist) / threshold

        y_dist = min(position[1] - self.y_min, self.y_max - position[1])
        if y_dist < threshold:
            penalty += (threshold - y_dist) / threshold

        return penalty

    def _calc_terrain_penalty(self, position: np.ndarray) -> float:
        if self.terrain is None:
            return 0.0

        terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
        terrain_dist = position[2] - terrain_z  # 距离海底（NED 坐标系中 z 向下为正）

        if terrain_dist < self.safe_dist:
            return max(0.0, (self.safe_dist - terrain_dist) / self.safe_dist)

        return 0.0

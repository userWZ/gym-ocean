"""
Docking task reward model.

Reward components:
    distance   : Potential-based shaping for dock approach
    alignment  : Proximity-weighted alignment penalty (stronger when close)
    speed      : Penalizes inappropriate approach speed
    corridor   : Rewards staying inside the approach cone
    docked     : Large terminal bonus for successful docking
    collision  : Large terminal penalty for collision
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


class DockingReward:
    """Reward model for the docking task."""

    def __init__(
        self,
        weights: Dict[str, float],
        docking_distance_threshold: float,
        alignment_threshold: float,
        max_distance: float,
        cruise_speed: float = 1.5,
        gamma: float = 0.99,
        approach_cone_angle: float = 30.0,
    ):
        self.weights = weights
        self.docking_distance_threshold = docking_distance_threshold
        self.alignment_threshold = alignment_threshold
        self.max_distance = max_distance
        self.cruise_speed = cruise_speed
        self.gamma = gamma
        self.approach_cone_angle_rad = np.deg2rad(approach_cone_angle)
        self._last_distance: float | None = None

    def reset(self) -> None:
        self._last_distance = None

    def compute(
        self, state_dict: Dict[str, Any], action: np.ndarray
    ) -> tuple[float, Dict[str, float]]:
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        distance = state_dict.get('docking_distance', self.max_distance)
        alignment = state_dict.get('docking_alignment', np.pi)
        approach_speed = state_dict.get('approach_speed', 0.0)
        cone_deviation = state_dict.get('cone_deviation', np.pi)
        collided = (
            state_dict.get('collided', False)
            or state_dict.get('seafloor_collision', False)
        )

        # 1. Distance: potential-based shaping  φ(s) = -d / d_max
        phi_now = -distance / max(self.max_distance, 1.0)
        if self._last_distance is not None:
            phi_last = -self._last_distance / max(self.max_distance, 1.0)
            r_distance = w.get('distance', 1.0) * (self.gamma * phi_now - phi_last)
        else:
            r_distance = 0.0
        self._last_distance = distance
        reward += r_distance
        info['r_distance'] = r_distance

        # 2. Alignment: proximity-weighted (exponential ramp, strong when close)
        #    Weight is already negative (penalty). Raw error is positive.
        proximity_weight = np.exp(-distance / 5.0)
        r_alignment = w.get('alignment', -0.3) * proximity_weight * alignment / np.pi
        reward += r_alignment
        info['r_alignment'] = r_alignment

        # 3. Approach speed management
        #    Weight is already negative (penalty). speed_error is positive.
        desired_speed = np.clip(distance / 15.0, 0.1, 1.0) * self.cruise_speed
        speed_error = abs(approach_speed - desired_speed) / max(self.cruise_speed, 0.1)
        r_speed = w.get('speed', -0.1) * speed_error
        reward += r_speed
        info['r_speed'] = r_speed

        # 4. Approach corridor: reward for staying inside the cone
        if cone_deviation < self.approach_cone_angle_rad:
            cone_quality = 1.0 - cone_deviation / self.approach_cone_angle_rad
        else:
            cone_quality = -0.5 * min(
                (cone_deviation - self.approach_cone_angle_rad) / self.approach_cone_angle_rad,
                1.0,
            )
        r_corridor = w.get('corridor', 0.1) * cone_quality
        reward += r_corridor
        info['r_corridor'] = r_corridor

        # 5. Collision penalty (terminal, weight is already negative)
        if collided:
            r_collision = w.get('collision', -20.0)
            reward += r_collision
            info['r_collision'] = r_collision

        # 6. Docked bonus (terminal, weight is already positive)
        if distance <= self.docking_distance_threshold and alignment <= self.alignment_threshold:
            r_docked = w.get('docked', 50.0)
            reward += r_docked
            info['r_docked'] = r_docked

        info['total'] = reward
        return reward, info

"""
逐航点导航奖励模型。

目标：弱化对“预设连续路径”的依赖，强化“到达当前航点 + 保持安全净空”。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class WaypointNavigationReward:
    """逐航点导航奖励计算器。"""

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        clearance_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        target_clearance: float,
    ):
        self.k_goal_distance = tracking_cfg.get('k_goal_distance', 0.8)
        self.k_heading = tracking_cfg.get('k_heading', 1.5)
        self.k_pitch = tracking_cfg.get('k_pitch', 1.5)
        self.k_progress = tracking_cfg.get('k_progress', 8.0)
        self.distance_norm = tracking_cfg.get('distance_norm', 30.0)

        self.waypoint_base_bonus = tracking_cfg.get('waypoint_bonus', 12.0)
        self.completion_bonus = tracking_cfg.get('completion_bonus', 40.0)

        self.k_attitude = tracking_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = tracking_cfg.get('k_yaw_rate', 0.05)

        self.target_clearance = target_clearance
        self.k_above = clearance_cfg.get('k_above', 0.05)
        self.k_below = clearance_cfg.get('k_below', 0.35)
        self.k_critical = clearance_cfg.get('k_critical', 3.0)
        self.critical_threshold = clearance_cfg.get('critical_threshold', 2.0)
        self.clearance_max_reward = clearance_cfg.get('max_reward', 1.0)

        self.collision_penalty = obstacle_cfg.get('collision_penalty', -20.0)

        self.reset()

    def reset(self) -> None:
        self.prev_progress = 0.0
        self._last_action: Optional[np.ndarray] = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Dict[str, float]:
        goal_distance = state_dict.get('current_waypoint_distance', 0.0)
        chi_error = state_dict.get('chi_error', 0.0)
        upsilon_error = state_dict.get('upsilon_error', 0.0)
        progress = state_dict.get('progress', 0.0)
        clearance = state_dict.get('clearance', self.target_clearance)

        components: Dict[str, float] = {}
        components['tracking'] = self._compute_tracking(goal_distance, chi_error, upsilon_error, progress)
        components['clearance'] = self._compute_clearance(clearance)
        components['waypoint_bonus'] = self._compute_waypoint_bonus(state_dict)
        components['roll_stability'] = self._compute_attitude(state_dict)

        collided = state_dict.get('collided', False) or state_dict.get('seafloor_collision', False)
        components['collision'] = self.collision_penalty if collided else 0.0

        components['smoothness'] = 0.0
        components['energy'] = 0.0
        components['obstacle_avoidance'] = 0.0
        components['completion'] = 0.0

        self.prev_progress = progress
        self._last_action = np.array(action, copy=True)
        return components

    def _compute_tracking(
        self,
        goal_distance: float,
        chi_error: float,
        upsilon_error: float,
        progress: float,
    ) -> float:
        distance_penalty = -(min(goal_distance / max(self.distance_norm, 1e-6), 1.0) ** 2) * self.k_goal_distance
        heading_penalty = -(chi_error ** 2) * self.k_heading
        pitch_penalty = -(upsilon_error ** 2) * self.k_pitch

        progress_delta = max(0.0, progress - self.prev_progress)
        progress_reward = progress_delta * self.k_progress

        return distance_penalty + heading_penalty + pitch_penalty + progress_reward

    def _compute_clearance(self, clearance: float) -> float:
        error = clearance - self.target_clearance
        if error >= 0:
            return np.exp(-self.k_above * error ** 2) * self.clearance_max_reward

        reward = -self.k_below * error ** 2
        if clearance < self.critical_threshold:
            reward -= self.k_critical * (self.critical_threshold - clearance)
        return reward

    def _compute_waypoint_bonus(self, state_dict: Dict[str, Any]) -> float:
        if not state_dict.get('waypoint_just_passed', False):
            return self.completion_bonus if state_dict.get('reached_goal', False) else 0.0

        wp_idx = state_dict.get('waypoint_index', 0)
        total_wp = max(state_dict.get('total_waypoints', 1), 1)
        progress_factor = (wp_idx + 1) / total_wp
        bonus = self.waypoint_base_bonus * (0.5 + 0.5 * progress_factor)

        if state_dict.get('reached_goal', False):
            bonus += self.completion_bonus
        return bonus

    def _compute_attitude(self, state_dict: Dict[str, Any]) -> float:
        roll = state_dict.get('roll', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 1:
            roll = attitude[0]
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        return -(roll ** 2) * self.k_attitude - (yaw_rate ** 2) * self.k_yaw_rate

"""地形跟踪奖励计算器。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TerrainFollowingReward:
    """地形跟踪奖励计算器。

    核心组件：
    - tracking: cross-track + heading + pitch + progress
    - clearance: band-aware 离底高度奖励
    - waypoint_bonus: 航点通过即时奖励
    - roll_stability: 姿态稳定
    - failure_guard: 触碰硬失败边界时的终端负反馈
    - collision: 碰撞惩罚
    """

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        clearance_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        target_clearance: float,
        accept_rad: float,
    ):
        self.k_cross_track = tracking_cfg.get("k_cross_track", 0.5)
        self.k_heading = tracking_cfg.get("k_heading", 2.0)
        self.k_pitch = tracking_cfg.get("k_pitch", 1.0)
        self.k_progress = tracking_cfg.get("k_progress", 5.0)
        self.max_cross_track = tracking_cfg.get("max_cross_track", 15.0)
        self.time_penalty = max(0.0, float(tracking_cfg.get("time_penalty", 0.0)))
        self.cross_track_soft_limit_ratio = float(
            tracking_cfg.get("cross_track_soft_limit_ratio", 1.0)
        )
        self.cross_track_boundary_penalty = max(
            0.0, float(tracking_cfg.get("cross_track_boundary_penalty", 0.0))
        )
        self.heading_soft_limit = tracking_cfg.get("heading_soft_limit")
        self.heading_boundary_penalty = max(
            0.0, float(tracking_cfg.get("heading_boundary_penalty", 0.0))
        )
        self.failure_guard_penalty = max(
            0.0, float(tracking_cfg.get("failure_guard_penalty", 0.0))
        )
        self.heading_failure_limit = tracking_cfg.get("heading_failure_limit")
        self.accept_rad = accept_rad

        self.k_clearance = clearance_cfg.get("k_clearance", 0.1)
        self.target_clearance = target_clearance
        self.clearance_range = tuple(
            clearance_cfg.get(
                "clearance_range",
                (
                    target_clearance - 1.0,
                    target_clearance + 1.0,
                ),
            )
        )
        self.k_above = clearance_cfg.get("k_above", 0.4)
        self.k_below = clearance_cfg.get("k_below", 1.5)
        self.k_critical = clearance_cfg.get("k_critical", 3.0)
        self.critical_threshold = clearance_cfg.get("critical_threshold", 2.0)
        self.clearance_max_reward = clearance_cfg.get("max_reward", 1.0)
        self.out_of_band_penalty = max(
            0.0, float(clearance_cfg.get("out_of_band_penalty", 0.0))
        )
        self.clearance_penalty_clip = clearance_cfg.get("penalty_clip", 3.0)

        self.waypoint_base_bonus = tracking_cfg.get("waypoint_bonus", 5.0)
        self.completion_bonus = tracking_cfg.get("completion_bonus", 20.0)

        self.k_attitude = tracking_cfg.get("k_attitude", 0.1)
        self.k_pitch_attitude = tracking_cfg.get("k_pitch_attitude", 0.0)
        self.k_yaw_rate = tracking_cfg.get("k_yaw_rate", 0.05)

        self.collision_penalty = obstacle_cfg.get("collision_penalty", -20.0)

        self.reset()

    def reset(self) -> None:
        self.prev_prog = 0.0
        self._last_action: Optional[np.ndarray] = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Dict[str, float]:
        """计算一步奖励，返回标准组件命名。"""
        e = state_dict.get("cross_track_error", 0.0)
        chi_error = state_dict.get("chi_error", 0.0)
        upsilon_error = state_dict.get("upsilon_error", 0.0)
        prog = state_dict.get("progress", 0.0)
        clearance = state_dict.get("clearance", self.target_clearance)
        target_clearance = state_dict.get("target_clearance", self.target_clearance)

        reward_components: Dict[str, float] = {}
        reward_components["tracking"] = self._compute_tracking(
            e,
            chi_error,
            upsilon_error,
            prog,
        )
        reward_components["clearance"] = self._compute_clearance(clearance, target_clearance)
        reward_components["waypoint_bonus"] = self._compute_waypoint_bonus(state_dict)
        reward_components["roll_stability"] = self._compute_attitude(state_dict)
        reward_components["time_penalty"] = -self.time_penalty
        reward_components["failure_guard"] = self._compute_failure_guard(
            e,
            chi_error,
            clearance,
        )

        collided = state_dict.get("collided", False) or state_dict.get("seafloor_collision", False)
        reward_components["collision"] = self.collision_penalty if collided else 0.0

        self.prev_prog = prog
        self._last_action = np.array(action, copy=True)
        return reward_components

    def _compute_tracking(
        self,
        e: float,
        chi_error: float,
        upsilon_error: float,
        prog: float,
    ) -> float:
        cross_track_ratio = min(abs(e) / self.max_cross_track, 1.0)
        cross_track_reward = -(cross_track_ratio**2) * self.k_cross_track
        if self.cross_track_boundary_penalty > 0.0 and self.cross_track_soft_limit_ratio < 1.0:
            soft_limit = max(0.0, self.max_cross_track * self.cross_track_soft_limit_ratio)
            if abs(e) > soft_limit:
                guard_denominator = max(self.max_cross_track - soft_limit, 1e-6)
                guard_ratio = min((abs(e) - soft_limit) / guard_denominator, 1.0)
                cross_track_reward -= self.cross_track_boundary_penalty * guard_ratio**2

        heading_reward = -(chi_error**2) * self.k_heading
        if self.heading_soft_limit is not None and self.heading_boundary_penalty > 0.0:
            heading_limit = max(0.0, float(self.heading_soft_limit))
            if abs(chi_error) > heading_limit:
                guard_denominator = max(np.pi - heading_limit, 1e-6)
                guard_ratio = min((abs(chi_error) - heading_limit) / guard_denominator, 1.0)
                heading_reward -= self.heading_boundary_penalty * guard_ratio**2
        pitch_reward = -(upsilon_error**2) * self.k_pitch

        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_failure_guard(
        self,
        cross_track_error: float,
        chi_error: float,
        clearance: float,
    ) -> float:
        """对齐硬失败边界，避免失败回合靠 dense shaping 保持高正分。"""
        if self.failure_guard_penalty <= 0.0:
            return 0.0

        penalty = 0.0
        if abs(cross_track_error) >= self.max_cross_track:
            penalty -= self.failure_guard_penalty
        if clearance <= self.critical_threshold:
            penalty -= self.failure_guard_penalty
        if self.heading_failure_limit is not None:
            heading_limit = max(0.0, float(self.heading_failure_limit))
            if abs(chi_error) >= heading_limit:
                penalty -= self.failure_guard_penalty
        return float(penalty)

    def _compute_clearance(
        self,
        clearance: float,
        target_clearance: Optional[float] = None,
    ) -> float:
        lower, upper = sorted(self.clearance_range)
        half_band = max((upper - lower) * 0.5, 1e-6)
        target = self.target_clearance if target_clearance is None else target_clearance
        normalized_error = (clearance - target) / half_band

        if lower <= clearance <= upper:
            reward = self.clearance_max_reward * max(0.0, 1.0 - normalized_error**2)
            return float(reward)

        if clearance > upper:
            band_gap = (clearance - upper) / half_band
            reward = -self.out_of_band_penalty - self.k_clearance * self.k_above * band_gap**2
        else:
            band_gap = (lower - clearance) / half_band
            reward = -self.out_of_band_penalty - self.k_clearance * self.k_below * band_gap**2
            if clearance < self.critical_threshold:
                reward -= self.k_critical * (self.critical_threshold - clearance)

        return float(max(reward, -self.clearance_penalty_clip))

    def _compute_waypoint_bonus(self, state_dict: Dict[str, Any]) -> float:
        if not state_dict.get("waypoint_just_passed", False):
            if state_dict.get("reached_goal", False):
                return self.completion_bonus
            return 0.0

        wp_idx = state_dict.get("waypoint_index", 0)
        total_wp = state_dict.get("total_waypoints", 1)
        progress_factor = (wp_idx + 1) / max(total_wp, 1)
        bonus = self.waypoint_base_bonus * (0.5 + 0.5 * progress_factor)

        if state_dict.get("reached_goal", False):
            bonus += self.completion_bonus

        return bonus

    def _compute_attitude(self, state_dict: Dict[str, Any]) -> float:
        roll = state_dict.get("roll", 0.0)
        pitch = state_dict.get("pitch", 0.0)
        attitude = state_dict.get("attitude")
        if attitude is not None:
            attitude_arr = np.asarray(attitude)
            if attitude_arr.size >= 1:
                roll = attitude_arr[0]
            if attitude_arr.size >= 2:
                pitch = attitude_arr[1]
        yaw_rate = state_dict.get("yaw_rate", 0.0)
        return (
            -(roll**2) * self.k_attitude
            - (pitch**2) * self.k_pitch_attitude
            - (yaw_rate**2) * self.k_yaw_rate
        )

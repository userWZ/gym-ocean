"""
轨迹跟踪任务奖励 v2。

精简为 4 个有效组件：
- tracking: 位置跟踪（position_error + velocity_error + heading_error）
- time_progress: 时间利用奖励（鼓励在规定时间内完成）
- attitude: 姿态稳定性
- completion: 轨迹完成奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TrajectoryTrackingReward:
    """轨迹跟踪奖励计算器 v2。"""

    def __init__(
        self,
        tracking_cfg: Optional[Dict[str, Any]] = None,
        attitude_cfg: Optional[Dict[str, Any]] = None,
        max_position_error: float = 10.0,
    ):
        tc = tracking_cfg or {}
        ac = attitude_cfg or {}

        # tracking
        self.k_position = tc.get("k_position", 2.0)
        self.k_velocity = tc.get("k_velocity", 0.5)
        self.k_heading = tc.get("k_heading", 1.0)
        self.position_scale = tc.get("position_scale", 10.0)
        self.velocity_scale = tc.get("velocity_scale", 2.0)

        # time_progress
        self.k_time_progress = tc.get("k_time_progress", 5.0)

        # attitude
        self.k_roll = ac.get("k_roll", 0.5)
        self.k_stability = ac.get("k_stability", 0.3)

        # completion / collision
        self.completion_bonus = tc.get("completion_bonus", 50.0)
        self.collision_penalty = tc.get("collision_penalty", -20.0)

        self.max_position_error = max_position_error
        self._prev_time_progress: float = 0.0

    def reset(self) -> None:
        self._prev_time_progress = 0.0

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Dict[str, float]:
        """
        计算奖励组件。

        Returns:
            reward_components: 名称 → 原始值
        """
        components: Dict[str, float] = {}

        # 1. tracking: position + velocity + heading
        components["tracking"] = self._compute_tracking(state_dict)

        # 2. time_progress: 鼓励沿时间轴推进
        components["time_progress"] = self._compute_time_progress(state_dict)

        # 3. attitude: 姿态稳定
        components["attitude"] = self._compute_attitude(state_dict)

        # 4. completion / collision
        if state_dict.get("trajectory_complete", False) and state_dict.get(
            "terminal_goal_reached", False
        ):
            components["completion"] = self.completion_bonus
        else:
            components["completion"] = 0.0

        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            components["collision"] = self.collision_penalty
        else:
            components["collision"] = 0.0

        return components

    def _compute_tracking(self, s: Dict[str, Any]) -> float:
        pos_err = s.get("position_error_magnitude", 0.0)
        vel_err = s.get("velocity_error_magnitude", 0.0)
        heading_err = abs(s.get("heading_error", 0.0))

        r_pos = -self.k_position * np.tanh(pos_err / self.position_scale)
        r_vel = -self.k_velocity * np.tanh(vel_err / self.velocity_scale)
        r_head = self.k_heading * (np.cos(heading_err) - 1.0)

        return float(r_pos + r_vel + r_head)

    def _compute_time_progress(self, s: Dict[str, Any]) -> float:
        tp = s.get("time_progress", 0.0)
        delta = tp - self._prev_time_progress
        self._prev_time_progress = tp
        return float(self.k_time_progress * max(delta, 0.0))

    def _compute_attitude(self, s: Dict[str, Any]) -> float:
        roll = abs(s.get("roll", 0.0))
        pitch = abs(s.get("pitch", 0.0))
        return float(-self.k_roll * (roll**2) - self.k_stability * (pitch**2))

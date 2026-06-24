"""
轨迹跟踪任务奖励 v2。

精简为 4 个有效组件：
- tracking: 位置跟踪（position_error + velocity_error + heading_error）
- error_progress: 位置误差下降量（米制差分，合并到 tracking）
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

        # tracking：位置误差、速度误差和航向误差共同构成主反馈。
        self.k_position = tc.get("k_position", 2.0)
        self.k_velocity = tc.get("k_velocity", 0.5)
        self.k_heading = tc.get("k_heading", 1.0)
        self.k_error_progress = tc.get("k_error_progress", 1.0)
        self.position_scale = tc.get("position_scale", 10.0)
        self.velocity_scale = tc.get("velocity_scale", 2.0)

        # time_progress：轨迹是时间参数化的，因此鼓励时间进度单调前进。
        self.k_time_progress = tc.get("k_time_progress", 5.0)

        # attitude：弱惩罚 roll/pitch，避免 agent 用不稳定姿态换取短期位置误差。
        self.k_roll = ac.get("k_roll", 0.5)
        self.k_stability = ac.get("k_stability", 0.3)

        # completion / collision：终止类事件的稀疏奖励。
        self.completion_bonus = tc.get("completion_bonus", 50.0)
        self.collision_penalty = tc.get("collision_penalty", -20.0)

        self.max_position_error = max_position_error
        self._prev_time_progress: float = 0.0
        self._prev_position_error: Optional[float] = None

    def reset(self) -> None:
        """重置上一时刻 time_progress，避免跨 episode 的差分奖励泄漏。"""
        self._prev_time_progress = 0.0
        self._prev_position_error = None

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
        # 只有“时间到终点”和“终点姿态/位置满足要求”同时满足才给 completion。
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
        """计算轨迹误差项。"""
        pos_err = s.get("position_error_magnitude", 0.0)
        vel_err = s.get("velocity_error_magnitude", 0.0)
        heading_err = abs(s.get("heading_error", 0.0))

        # tanh 将大误差压到有限范围，避免初期偏离太远时 reward 爆炸。
        r_pos = -self.k_position * np.tanh(pos_err / self.position_scale)
        r_vel = -self.k_velocity * np.tanh(vel_err / self.velocity_scale)
        # cos(e)-1 在 e=0 时为 0，偏离越大越负，天然有角度周期性。
        r_head = self.k_heading * (np.cos(heading_err) - 1.0)
        if self._prev_position_error is None:
            error_progress = 0.0
        else:
            # 米制误差下降为正，远离轨迹为负；clip 防止单步异常跳变支配奖励。
            error_progress = np.clip(self._prev_position_error - pos_err, -2.0, 2.0)
        self._prev_position_error = pos_err
        r_progress = self.k_error_progress * error_progress

        return float(r_pos + r_vel + r_head + r_progress)

    def _compute_time_progress(self, s: Dict[str, Any]) -> float:
        """计算时间进度差分奖励。"""
        tp = s.get("time_progress", 0.0)
        delta = tp - self._prev_time_progress
        self._prev_time_progress = tp
        # 防止异常回退时间带来负奖励；轨迹时间由 env 控制，理论上单调。
        return float(self.k_time_progress * max(delta, 0.0))

    def _compute_attitude(self, s: Dict[str, Any]) -> float:
        """姿态稳定正则。"""
        roll = abs(s.get("roll", 0.0))
        pitch = abs(s.get("pitch", 0.0))
        return float(-self.k_roll * (roll**2) - self.k_stability * (pitch**2))

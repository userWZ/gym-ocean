"""
路径跟踪奖励计算器 v2。

v2 改进（参照 TerrainFollowingReward / PathColav3d）：
- 使用 5 个核心组件组织 dense reward
- 移除 sonar-based obstacle_avoidance（v2 不使用声纳）
- 新增 waypoint_bonus（航点通过即时奖励）
- 移除终点 completion bonus；success 只用于评估，不参与 dense reward。
- 参照 PathColav3d 成功案例加入 pitch、control_quality、motion_stability。
- cross_track 归一化到 [0,1] 后平方
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class PathFollowingReward:
    """
    路径跟踪奖励计算器 v2。

    组件:
        - tracking: 路径跟踪 (cross_track + heading + pitch + progress)
        - waypoint_bonus: 航点通过即时奖励
        - control_quality: 动作平滑 + 控制幅值 + 能效弱正则
        - motion_stability: roll/pitch/yaw_rate 稳定性
        - collision: 碰撞惩罚
    """

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        accept_rad: float,
        control_cfg: Optional[Dict[str, Any]] = None,
        stability_cfg: Optional[Dict[str, Any]] = None,
    ):
        # tracking_cfg/obstacle_cfg 来自 YAML，默认值用于无配置的单元测试场景。
        self.k_cross_track = tracking_cfg.get("k_cross_track", 0.5)
        self.k_heading = tracking_cfg.get("k_heading", 2.0)
        self.k_pitch = tracking_cfg.get("k_pitch", 2.0)
        self.k_progress = tracking_cfg.get("k_progress", 5.0)
        self.max_cross_track = tracking_cfg.get("max_cross_track", 15.0)
        self.accept_rad = accept_rad

        self.waypoint_base_bonus = tracking_cfg.get("waypoint_bonus", 5.0)

        control_cfg = control_cfg or {}
        self.k_smoothness = control_cfg.get("k_smoothness", tracking_cfg.get("k_smoothness", 0.1))
        self.k_control_efficiency = control_cfg.get(
            "k_control_efficiency",
            tracking_cfg.get("k_control_efficiency", 0.05),
        )
        self.energy_penalty_coeff = control_cfg.get(
            "energy_penalty_coeff",
            tracking_cfg.get("energy_penalty_coeff", 0.0),
        )
        self.efficiency_reward_coeff = control_cfg.get(
            "efficiency_reward_coeff",
            tracking_cfg.get("efficiency_reward_coeff", 0.0),
        )
        self.power_scale = max(control_cfg.get("power_scale", 100.0), 1e-9)

        stability_cfg = stability_cfg or {}
        self.k_attitude = stability_cfg.get("k_attitude", tracking_cfg.get("k_attitude", 0.1))
        self.k_yaw_rate = stability_cfg.get("k_yaw_rate", tracking_cfg.get("k_yaw_rate", 0.05))

        self.collision_penalty = obstacle_cfg.get("collision_penalty", -20.0)

        self.reset()

    def reset(self) -> None:
        """重置差分进度缓存。"""
        self.prev_prog = 0.0
        self.prev_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Dict[str, float]:
        """计算一步奖励，返回标准组件命名。

        BaseAUVEnv 会把这里返回的组件按照 reward_weights 再次加权求和。
        """
        e = state_dict.get("cross_track_error", 0.0)
        chi_error = state_dict.get("chi_error", 0.0)
        upsilon_error = state_dict.get("upsilon_error", 0.0)
        prog = state_dict.get("progress", 0.0)

        components: Dict[str, float] = {}

        # tracking 是主项：路径横向误差、航向误差和正向进度。
        components["tracking"] = self._compute_tracking(e, chi_error, upsilon_error, prog)
        components["waypoint_bonus"] = self._compute_waypoint_bonus(state_dict)
        components["control_quality"] = self._compute_control_quality(state_dict, action)
        components["motion_stability"] = self._compute_motion_stability(state_dict)

        collided = state_dict.get("collided", False) or state_dict.get("seafloor_collision", False)
        # collision 是终止事件惩罚；终止本身由 BaseAUVEnv/TerminationTracker 决定。
        components["collision"] = self.collision_penalty if collided else 0.0

        self.prev_prog = prog
        self.prev_action = np.asarray(action, dtype=float).copy()
        return components

    def _compute_tracking(
        self,
        e: float,
        chi_error: float,
        upsilon_error: float,
        prog: float,
    ) -> float:
        """路径跟踪密集奖励。"""
        # 横向误差先归一化再平方，避免不同路径尺度下 reward 数值失衡。
        cross_track_ratio = min(abs(e) / self.max_cross_track, 1.0)
        cross_track_reward = -(cross_track_ratio**2) * self.k_cross_track

        # 航向误差直接使用 rad^2；chi_error 由 env 保证 wrap 到 [-pi, pi]。
        heading_reward = -(chi_error**2) * self.k_heading

        # 3D 路径跟踪必须约束垂向/俯仰误差，否则容易靠 progress 拿分但 pitch 失稳。
        pitch_reward = -(upsilon_error**2) * self.k_pitch

        # 只奖励向前推进，倒退/停滞为 0。
        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_waypoint_bonus(self, state_dict: Dict[str, Any]) -> float:
        """航点通过事件奖励。"""
        if not state_dict.get("waypoint_just_passed", False):
            return 0.0

        wp_idx = state_dict.get("waypoint_index", 0)
        total_wp = state_dict.get("total_waypoints", 1)

        # 越靠后的航点 bonus 越高，鼓励持续完成整条路径。
        progress_factor = (wp_idx + 1) / max(total_wp, 1)
        return self.waypoint_base_bonus * (0.5 + 0.5 * progress_factor)

    def _compute_control_quality(self, state_dict: Dict[str, Any], action: np.ndarray) -> float:
        """动作平滑、控制幅值和能效弱正则，参照 PathColav3d 的 control_quality。"""
        action = np.asarray(action, dtype=float)

        smoothness_reward = 0.0
        if self.prev_action is not None and self.prev_action.shape == action.shape:
            smoothness_reward = -np.linalg.norm(action - self.prev_action) * self.k_smoothness

        control_efficiency_reward = -float(np.sum(action**2)) * self.k_control_efficiency

        power = float(state_dict.get("power", 0.0))
        power_penalty = -((power / self.power_scale) ** 2) * self.energy_penalty_coeff

        energy_efficiency = float(state_dict.get("energy_efficiency", 0.0))
        efficiency_reward = energy_efficiency * self.efficiency_reward_coeff

        return smoothness_reward + control_efficiency_reward + power_penalty + efficiency_reward

    def _compute_motion_stability(self, state_dict: Dict[str, Any]) -> float:
        """弱姿态正则，主要抑制 roll、pitch 和 yaw_rate 的异常震荡。"""
        roll = state_dict.get("roll", 0.0)
        pitch = 0.0
        attitude = state_dict.get("attitude")
        if attitude is not None:
            attitude = np.asarray(attitude, dtype=float)
        if attitude is not None and attitude.size >= 2:
            roll = attitude[0]
            pitch = attitude[1]
        yaw_rate = state_dict.get("yaw_rate", 0.0)
        return -(roll**2 + pitch**2) * self.k_attitude - (yaw_rate**2) * self.k_yaw_rate

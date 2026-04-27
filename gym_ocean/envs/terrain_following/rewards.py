"""
地形跟踪奖励计算器 v2。

v2 改进：
- 从 7 个组件精简为 4 个核心组件
- clearance 使用 band-aware 连续势能场
- 新增航点通过即时奖励（增强正反馈）
- 移除 energy/smoothness/obstacle_avoidance 低效组件
- 提高进度奖励权重，确保前进有足够激励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TerrainFollowingReward:
    """
    地形跟踪奖励计算器 v2。

    组件:
        - tracking: 路径跟踪 (cross_track + heading + progress)
        - clearance: 高度保持 (连续势能场)
        - waypoint_bonus: 航点通过即时奖励
        - attitude: 姿态稳定性

    已移除 (v1 → v2):
        - smoothness (贡献 ~0.01/步，增加噪声)
        - energy (贡献 ~0.01/步，不影响决策)
        - obstacle_avoidance (v2 无独立障碍物)
        - completion (被 waypoint_bonus 替代)
    """

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        clearance_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        target_clearance: float,
        accept_rad: float,
    ):
        """
        Args:
            tracking_cfg: 路径跟踪配置
            clearance_cfg: 高度保持配置
            obstacle_cfg: 避障配置 (v2 中仅用于兼容)
            target_clearance: 目标离地高度
            accept_rad: 航点接受半径
        """
        self.k_cross_track = tracking_cfg.get("k_cross_track", 0.5)
        self.k_heading = tracking_cfg.get("k_heading", 2.0)
        self.k_pitch = tracking_cfg.get("k_pitch", 1.0)
        self.k_progress = tracking_cfg.get("k_progress", 5.0)
        self.max_cross_track = tracking_cfg.get("max_cross_track", 15.0)
        self.accept_rad = accept_rad

        # 高度保持参数 (v2: band-aware 连续势能场)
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
        self.clearance_penalty_clip = clearance_cfg.get("penalty_clip", 3.0)

        # 航点通过奖励参数
        self.waypoint_base_bonus = tracking_cfg.get("waypoint_bonus", 5.0)
        self.completion_bonus = tracking_cfg.get("completion_bonus", 20.0)

        # 姿态稳定参数
        self.k_attitude = tracking_cfg.get("k_attitude", 0.1)
        self.k_yaw_rate = tracking_cfg.get("k_yaw_rate", 0.05)

        # 碰撞惩罚（v2 碰撞缓冲模式下的单次惩罚）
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
        """计算一步奖励 v2，返回标准组件命名。"""
        e = state_dict.get("cross_track_error", 0.0)
        chi_error = state_dict.get("chi_error", 0.0)
        upsilon_error = state_dict.get("upsilon_error", 0.0)
        prog = state_dict.get("progress", 0.0)
        clearance = state_dict.get("clearance", self.target_clearance)
        target_clearance = state_dict.get("target_clearance", self.target_clearance)

        reward_components: Dict[str, float] = {}

        # 1. 路径跟踪奖励
        reward_components["tracking"] = self._compute_tracking_v2(
            e,
            chi_error,
            upsilon_error,
            prog,
        )

        # 2. 高度保持奖励（连续势能场）
        reward_components["clearance"] = self._compute_clearance_v2(clearance, target_clearance)

        # 3. 航点通过奖励
        reward_components["waypoint_bonus"] = self._compute_waypoint_bonus(state_dict)

        # 4. 姿态稳定性
        reward_components["roll_stability"] = self._compute_attitude(state_dict)

        # 5. 碰撞惩罚
        collided = state_dict.get("collided", False) or state_dict.get("seafloor_collision", False)
        reward_components["collision"] = self.collision_penalty if collided else 0.0

        # 兼容性占位
        reward_components["smoothness"] = 0.0
        reward_components["energy"] = 0.0
        reward_components["obstacle_avoidance"] = 0.0
        reward_components["completion"] = 0.0

        self.prev_prog = prog
        self._last_action = np.array(action, copy=True)

        return reward_components

    def _compute_tracking_v2(
        self,
        e: float,
        chi_error: float,
        upsilon_error: float,
        prog: float,
    ) -> float:
        """
        路径跟踪奖励 v2。

        改进:
        - 横向误差归一化到 [0,1] 后平方，避免量纲问题
        - 保留 pitch_error，给局部垂向制导明确训练信号
        - k_progress 提高到 15.0，确保前进有足够正反馈
        """
        cross_track_ratio = min(abs(e) / self.max_cross_track, 1.0)
        cross_track_reward = -(cross_track_ratio**2) * self.k_cross_track

        heading_reward = -(chi_error**2) * self.k_heading
        pitch_reward = -(upsilon_error**2) * self.k_pitch

        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_clearance_v2(
        self,
        clearance: float,
        target_clearance: Optional[float] = None,
    ) -> float:
        """
        高度保持奖励 v2 — 连续势能场。

        设计原则:
        - 在目标 clearance band 内给正奖励，越接近目标越高
        - 超出 band 后转为负奖励，防止“高空走路径”钻空子
        - 低于 band 的惩罚比高于 band 更强，保留安全侧偏置
        - 极端惩罚仅在 clearance < critical_threshold 时触发
        """
        lower, upper = sorted(self.clearance_range)
        half_band = max((upper - lower) * 0.5, 1e-6)
        target = self.target_clearance if target_clearance is None else target_clearance
        normalized_error = (clearance - target) / half_band

        if lower <= clearance <= upper:
            reward = self.clearance_max_reward * max(0.0, 1.0 - normalized_error**2)
            return float(reward)

        if clearance > upper:
            band_gap = (clearance - upper) / half_band
            reward = -self.k_clearance * self.k_above * band_gap**2
        else:
            band_gap = (lower - clearance) / half_band
            reward = -self.k_clearance * self.k_below * band_gap**2
            if clearance < self.critical_threshold:
                reward -= self.k_critical * (self.critical_threshold - clearance)

        return float(max(reward, -self.clearance_penalty_clip))

    def _compute_waypoint_bonus(self, state_dict: Dict[str, Any]) -> float:
        """
        航点通过即时奖励。

        每通过一个航点给予 base_bonus 分，越靠后的航点奖励越高。
        全部通过额外给 completion_bonus。
        """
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
        """姿态稳定性奖励 (简化版)。"""
        roll = state_dict.get("roll", 0.0)
        attitude = state_dict.get("attitude")
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 1:
            roll = attitude[0]
        yaw_rate = state_dict.get("yaw_rate", 0.0)
        return -(roll**2) * self.k_attitude - (yaw_rate**2) * self.k_yaw_rate

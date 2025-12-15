"""地形跟踪奖励计算器。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TerrainFollowingReward:
    """
    地形跟踪奖励计算器。
    
    与 PathFollowingReward 的区别：
    - 增加 clearance（高度保持）奖励
    - 侧重于保持与海底的目标距离
    """

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        clearance_cfg: Dict[str, Any],
        target_clearance: float,
        accept_rad: float,
    ):
        """
        Args:
            tracking_cfg: 路径跟踪配置
            clearance_cfg: 高度保持配置
            target_clearance: 目标离地高度
            accept_rad: 航点接受半径
        """
        # 路径跟踪参数
        self.k_cross_track = tracking_cfg.get('k_cross_track', 0.01)
        self.k_heading = tracking_cfg.get('k_heading', 2.0)
        self.k_pitch = tracking_cfg.get('k_pitch', 2.0)
        self.k_progress = tracking_cfg.get('k_progress', 0.0)
        self.k_smoothness = tracking_cfg.get('k_smoothness', 0.1)
        self.k_control_efficiency = tracking_cfg.get('k_control_efficiency', 0.05)
        self.k_attitude = tracking_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = tracking_cfg.get('k_yaw_rate', 0.05)
        self.completion_bonus = tracking_cfg.get('completion_bonus', 100.0)
        self.accept_rad = accept_rad
        
        # 高度保持参数
        self.k_clearance = clearance_cfg.get('k_clearance', 0.1)
        self.target_clearance = target_clearance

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
        e = state_dict.get('cross_track_error', 0.0)
        chi_error = state_dict.get('chi_error', 0.0)
        upsilon_error = state_dict.get('upsilon_error', 0.0)
        prog = state_dict.get('progress', 0.0)
        clearance = state_dict.get('clearance', self.target_clearance)

        reward_components: Dict[str, float] = {}

        # 路径跟踪奖励
        reward_components['tracking'] = self._compute_path_tracking_reward(
            e, chi_error, upsilon_error, prog
        )
        
        # 高度保持奖励
        reward_components['clearance'] = self._compute_clearance_reward(clearance)
        
        # 完成奖励
        reward_components['completion'] = self._compute_completion_reward(state_dict)
        
        # 控制质量奖励
        smoothness_reward, energy_reward = self._compute_control_quality_reward(action, energy_monitor)
        reward_components['smoothness'] = smoothness_reward
        reward_components['energy'] = energy_reward
        
        # 姿态稳定性
        reward_components['roll_stability'] = self._compute_motion_stability_reward(state_dict)

        # 更新状态
        self.prev_prog = prog
        self._last_action = np.array(action, copy=True)
        
        return reward_components

    def _compute_path_tracking_reward(
        self,
        e: float,
        chi_error: float,
        upsilon_error: float,
        prog: float
    ) -> float:
        """路径跟踪奖励。"""
        cross_track_reward = -(e ** 2) * self.k_cross_track
        heading_reward = -(chi_error ** 2) * self.k_heading
        pitch_reward = -(upsilon_error ** 2) * self.k_pitch

        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_clearance_reward(self, clearance: float) -> float:
        """
        高度保持奖励。
        
        目标：保持与海底的目标距离。
        """
        clearance_error = abs(clearance - self.target_clearance)
        # 使用平方惩罚，误差越大惩罚越重
        return -(clearance_error ** 2) * self.k_clearance

    def _compute_completion_reward(self, state_dict: Dict[str, Any]) -> float:
        """完成奖励。"""
        if state_dict.get('reached_goal', False):
            return self.completion_bonus
        goal_distance = state_dict.get('goal_distance')
        if goal_distance is not None and goal_distance < self.accept_rad:
            return self.completion_bonus
        return 0.0

    def _compute_control_quality_reward(
        self, action: np.ndarray, energy_monitor=None
    ) -> tuple[float, float]:
        """控制质量奖励（平滑度 + 能耗）。"""
        smoothness_reward = 0.0
        if self._last_action is not None:
            action_change = np.linalg.norm(action - self._last_action)
            smoothness_reward = -action_change * self.k_smoothness

        control_magnitude = float(np.sum(action ** 2))
        efficiency_reward = -control_magnitude * self.k_control_efficiency

        energy_reward = 0.0
        if energy_monitor is not None:
            energy_reward = energy_monitor.calculate_energy_reward()

        return smoothness_reward + efficiency_reward, energy_reward

    def _compute_motion_stability_reward(self, state_dict: Dict[str, Any]) -> float:
        """姿态稳定性奖励。"""
        roll = state_dict.get('roll', 0.0)
        pitch = state_dict.get('pitch', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 2:
            pitch = attitude[1]
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        return -(roll ** 2 + pitch ** 2) * self.k_attitude - (yaw_rate ** 2) * self.k_yaw_rate

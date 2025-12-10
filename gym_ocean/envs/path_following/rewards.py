from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class PathFollowingReward:
    """路径跟踪奖励计算器。"""

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        accept_rad: float,
    ):
        """
        Args:
            tracking_cfg: reward_configs.tracking 配置
            obstacle_cfg: reward_configs.obstacle_avoidance 配置
            accept_rad: 航点接受半径
        """
        # 路径跟踪参数
        self.k_cross_track = tracking_cfg.get('k_cross_track', 1.0)
        self.k_heading = tracking_cfg.get('k_heading', 2.0)
        self.k_pitch = tracking_cfg.get('k_pitch', 2.0)
        self.k_progress = tracking_cfg.get('k_progress', 5.0)
        self.k_smoothness = tracking_cfg.get('k_smoothness', 0.1)
        self.k_control_efficiency = tracking_cfg.get('k_control_efficiency', 0.05)
        self.k_attitude = tracking_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = tracking_cfg.get('k_yaw_rate', 0.05)
        self.completion_bonus = tracking_cfg.get('completion_bonus', 100.0)
        self.accept_rad = accept_rad

        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])

        self.reset()

    def reset(self) -> None:
        self.prev_prog = 0.0
        self._last_action: Optional[np.ndarray] = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ):
        """计算一步奖励，返回标准组件命名。"""
        e = state_dict.get('cross_track_error', 0.0)
        chi_error = state_dict.get('chi_error', 0.0)
        upsilon_error = state_dict.get('upsilon_error', 0.0)
        prog = state_dict.get('progress', 0.0)

        reward_components: Dict[str, float] = {}

        reward_components['tracking'] = self._compute_path_tracking_reward(
            e, chi_error, upsilon_error, prog
        )
        reward_components['completion'] = self._compute_completion_reward(state_dict)
        smoothness_reward, energy_reward = self._compute_control_quality_reward(action, energy_monitor)
        reward_components['smoothness'] = smoothness_reward
        reward_components['energy'] = energy_reward
        reward_components['roll_stability'] = self._compute_motion_stability_reward(state_dict)

        if 'sensor_readings' in state_dict:
            reward_components['obstacle_avoidance'] = self._penalize_obstacle_closeness(
                state_dict['sensor_readings'],
                self.sonar_range,
                self.sensor_span,
                self.sensor_suite
            )
        else:
            reward_components['obstacle_avoidance'] = 0.0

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
        cross_track_reward = -(e ** 2) * self.k_cross_track
        heading_reward = -(chi_error ** 2) * self.k_heading
        pitch_reward = -(upsilon_error ** 2) * self.k_pitch

        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_completion_reward(self, state_dict: Dict[str, Any]) -> float:
        if state_dict.get('reached_goal', False):
            return self.completion_bonus
        goal_distance = state_dict.get('goal_distance')
        if goal_distance is not None and goal_distance < self.accept_rad:
            return self.completion_bonus
        return 0.0

    def _compute_control_quality_reward(self, action: np.ndarray, energy_monitor=None) -> tuple[float, float]:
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
        roll = state_dict.get('roll', 0.0)
        pitch = state_dict.get('pitch', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 2:
            pitch = attitude[1]
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        return -(roll ** 2 + pitch ** 2) * self.k_attitude - (yaw_rate ** 2) * self.k_yaw_rate

    def _penalize_obstacle_closeness(
        self,
        sensor_readings: np.ndarray,
        sonar_range: float,
        sensor_span,
        sensor_suite
    ) -> float:
        reward_colav = 0.0
        sensor_suite_correction = 0.0
        gamma_c = sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        horizontal_angles = np.linspace(
            -sensor_span[0] / 2, sensor_span[0] / 2, sensor_suite[0]
        )
        vertical_angles = np.linspace(
            -sensor_span[1] / 2, sensor_span[1] / 2, sensor_suite[1]
        )

        for i, horizontal_angle in enumerate(horizontal_angles):
            if horizontal_angles[-1] == 0:
                horizontal_factor = 1.0
            else:
                horizontal_factor = (1 - (abs(horizontal_angle) / abs(horizontal_angles[-1])))
            for j, vertical_angle in enumerate(vertical_angles):
                if vertical_angles[-1] == 0:
                    vertical_factor = 1.0
                else:
                    vertical_factor = (1 - (abs(vertical_angle) / abs(vertical_angles[-1])))
                beta = vertical_factor * horizontal_factor + epsilon
                sensor_suite_correction += beta
                reward_colav += (
                    beta * (1 / (gamma_c * max(1 - sensor_readings[j, i], epsilon_closeness) ** 2))
                ) ** 2

        if sensor_suite_correction == 0:
            return 0.0
        return -reward_colav / sensor_suite_correction

"""
悬停任务的奖励计算（二级架构）。

奖励组件：
    - position_tracking: 位置跟踪奖励（position + velocity + stability）
    - attitude_stability: 姿态稳定性（roll + pitch + yaw_rate）
    - smoothness: 动作平滑���
    - energy: 能量效率
    - obstacle_avoidance: 避障（如有传感器）
    - collision: 碰撞惩罚
    - success: 任务完成奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class HoverReward:
    """悬停任务的奖励计算器（二级架构）。"""

    def __init__(
        self,
        position_tracking_cfg: Dict[str, Any],
        attitude_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        position_tolerance: float,
        hold_duration: int,
        max_position_error: float,
    ):
        """
        Args:
            position_tracking_cfg: reward_configs.position_tracking 配置
            attitude_cfg: reward_configs.attitude_stability 配置
            obstacle_cfg: reward_configs.obstacle_avoidance 配置
            position_tolerance: 判定稳定的位置容差
            hold_duration: 需要保持的步数
            max_position_error: 最大允许位置误差（用于归一化）
        """
        # 位置跟踪参数
        self.k_position = position_tracking_cfg.get('k_position', 1.0)
        self.k_velocity = position_tracking_cfg.get('k_velocity', 0.5)
        self.k_stability_bonus = position_tracking_cfg.get('k_stability_bonus', 0.1)
        self.k_stability_progress = position_tracking_cfg.get('k_stability_progress', 0.5)
        self.success_bonus = position_tracking_cfg.get('success_bonus', 100.0)

        # 姿态稳定参数
        self.k_attitude = attitude_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = attitude_cfg.get('k_yaw_rate', 0.05)

        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])

        # 任务参数
        self.position_tolerance = position_tolerance
        self.hold_duration = hold_duration
        self.max_position_error = max_position_error

        # 状态
        self._last_action: Optional[np.ndarray] = None
        self.k_smoothness = position_tracking_cfg.get('k_smoothness', 0.1)
        self.k_control_efficiency = position_tracking_cfg.get('k_control_efficiency', 0.05)

    def reset(self) -> None:
        """重置内部状态。"""
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> tuple[Dict[str, float], Dict[str, float]]:
        """
        计算奖��组件。

        Args:
            state_dict: 状态字典（包含 position_error, velocity, attitude 等）
            action: 当前动作
            energy_monitor: 能量监控器（可选）

        Returns:
            reward_components: 奖励组件字典
            info: 详细信息字典
        """
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # 1. 位置跟踪（综合奖励）
        reward_components['position_tracking'], tracking_info = self._compute_position_tracking(
            state_dict
        )
        info.update(tracking_info)

        # 2. 姿态稳定
        reward_components['attitude_stability'] = self._compute_attitude_stability(state_dict)

        # 3. 控制质量（平滑度 + 效率）
        smoothness, energy_ctl = self._compute_control_quality(action)
        reward_components['smoothness'] = smoothness
        info['smoothness_raw'] = smoothness
        info['control_efficiency'] = energy_ctl

        # 4. 能量效率
        if energy_monitor is not None:
            reward_components['energy'] = energy_monitor.calculate_energy_reward()
        else:
            reward_components['energy'] = 0.0

        # 5. 避障
        if 'sensor_readings' in state_dict:
            reward_components['obstacle_avoidance'] = self._compute_obstacle_avoidance(
                state_dict['sensor_readings']
            )
        else:
            reward_components['obstacle_avoidance'] = 0.0

        # 6. 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -10.0
            info['collision_penalty'] = -10.0
        else:
            reward_components['collision'] = 0.0

        # 7. 任务完成奖励
        consecutive = state_dict.get('consecutive_stable_steps', 0)
        if consecutive >= self.hold_duration:
            reward_components['success'] = self.success_bonus
            info['success_bonus'] = self.success_bonus
        else:
            reward_components['success'] = 0.0

        # 更新状态
        self._last_action = np.array(action, copy=True)

        return reward_components, info

    def _compute_position_tracking(self, state_dict: Dict[str, Any]) -> tuple[float, Dict[str, float]]:
        """
        计算位置跟踪奖励（综合）。

        组成：
            - 位置误差惩罚（归一化）
            - 速度惩罚（鼓励静止）
            - 稳定奖励（在容差内）
            - 稳定进度奖励（随时间累积）
        """
        info = {}

        # 位置误差（归一化到 [0, 1]）
        position_error = state_dict.get('position_error', 0.0)
        normalized_error = min(position_error / self.max_position_error, 1.0)
        position_penalty = -(normalized_error ** 2) * self.k_position
        info['position_penalty'] = position_penalty

        # 速度惩罚（鼓励保持静止）
        velocity = state_dict.get('velocity', np.zeros(3))
        if isinstance(velocity, np.ndarray):
            speed = float(np.linalg.norm(velocity))
        else:
            speed = 0.0
        velocity_penalty = -(speed ** 2) * self.k_velocity
        info['velocity_penalty'] = velocity_penalty

        # 稳定奖励（在容差内）
        is_stable = position_error <= self.position_tolerance
        stability_bonus = self.k_stability_bonus if is_stable else 0.0
        info['stability_bonus'] = stability_bonus

        # 稳定进度奖励（0~1，随着连续保持时间增加）
        stability_progress = state_dict.get('stability_progress', 0.0)
        progress_reward = stability_progress * self.k_stability_progress
        info['stability_progress_reward'] = progress_reward

        total = position_penalty + velocity_penalty + stability_bonus + progress_reward
        return total, info

    def _compute_attitude_stability(self, state_dict: Dict[str, Any]) -> float:
        """
        计算姿态稳定性奖励。

        惩罚：
            - Roll/Pitch 偏离零点
            - 偏航率过大
        """
        roll = state_dict.get('roll', 0.0)
        pitch = state_dict.get('pitch', 0.0)

        # 从 attitude 中提取（如果提供）
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 2:
            roll = attitude[0]
            pitch = attitude[1]

        yaw_rate = state_dict.get('yaw_rate', 0.0)

        attitude_penalty = -(roll ** 2 + pitch ** 2) * self.k_attitude
        yaw_rate_penalty = -(yaw_rate ** 2) * self.k_yaw_rate

        return attitude_penalty + yaw_rate_penalty

    def _compute_control_quality(self, action: np.ndarray) -> tuple[float, float]:
        """
        计算控制质量奖励。

        Returns:
            smoothness_reward: 动作平滑度奖励
            efficiency_reward: 控制效率奖励
        """
        smoothness_reward = 0.0
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            smoothness_reward = -action_change * self.k_smoothness

        control_magnitude = float(np.sum(action ** 2))
        efficiency_reward = -control_magnitude * self.k_control_efficiency

        return smoothness_reward, efficiency_reward

    def _compute_obstacle_avoidance(self, sensor_readings: np.ndarray) -> float:
        """
        计算避障奖励（基于传感器读数）。

        Args:
            sensor_readings: 传感器读数数组 [vertical_sensors, horizontal_sensors]

        Returns:
            float: 避障奖励（负值表示惩罚）
        """
        reward_colav = 0.0
        sensor_suite_correction = 0.0
        gamma_c = self.sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        horizontal_angles = np.linspace(
            -self.sensor_span[0] / 2, self.sensor_span[0] / 2, self.sensor_suite[0]
        )
        vertical_angles = np.linspace(
            -self.sensor_span[1] / 2, self.sensor_span[1] / 2, self.sensor_suite[1]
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

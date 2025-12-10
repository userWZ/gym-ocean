"""
轨迹跟踪任务的奖励计算（二级架构）。

参考 TT_OA 项目的奖励设计，包含：
    - position_tracking: 位置跟踪奖励（position_error + progress）
    - velocity_tracking: 速度跟踪奖励（velocity_error）
    - attitude_tracking: 姿态跟踪奖励（pitch_error + yaw_error）
    - smoothness: 动作平滑度
    - energy: 能量效率
    - obstacle_avoidance: 避障（如有传感器）
    - collision: 碰撞惩罚
    - completion: 轨迹完成奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TrajectoryTrackingReward:
    """轨迹跟踪任务的奖励计算器（二级架构）。"""

    def __init__(
        self,
        position_tracking_cfg: Dict[str, Any],
        velocity_tracking_cfg: Dict[str, Any],
        attitude_tracking_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        max_position_error: float,
    ):
        """
        Args:
            position_tracking_cfg: reward_configs.position_tracking 配置
            velocity_tracking_cfg: reward_configs.velocity_tracking 配置
            attitude_tracking_cfg: reward_configs.attitude_tracking 配置
            obstacle_cfg: reward_configs.obstacle_avoidance 配置
            max_position_error: 最大允许位置误差（用于归一化和截断）
        """
        # 位置跟踪参数
        self.k_position = position_tracking_cfg.get('k_position', 1.0)
        self.k_progress = position_tracking_cfg.get('k_progress', 0.5)
        self.position_scale = position_tracking_cfg.get('position_scale', 10.0)
        self.completion_bonus = position_tracking_cfg.get('completion_bonus', 100.0)

        # 速度跟踪参数
        self.k_velocity = velocity_tracking_cfg.get('k_velocity', 0.5)
        self.velocity_scale = velocity_tracking_cfg.get('velocity_scale', 2.0)

        # 姿态跟踪参数
        self.k_pitch = attitude_tracking_cfg.get('k_pitch', 0.5)
        self.k_yaw = attitude_tracking_cfg.get('k_yaw', 0.5)
        self.k_attitude_stability = attitude_tracking_cfg.get('k_attitude_stability', 0.1)
        self.k_yaw_rate = attitude_tracking_cfg.get('k_yaw_rate', 0.05)

        # 控制质量参数
        self.k_smoothness = position_tracking_cfg.get('k_smoothness', 0.1)
        self.k_control_efficiency = position_tracking_cfg.get('k_control_efficiency', 0.05)

        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])
        self.safe_distance = obstacle_cfg.get('safe_distance', 3.0)

        # 任务参数
        self.max_position_error = max_position_error

        # 状态
        self._last_action: Optional[np.ndarray] = None
        self._last_position_error: Optional[float] = None
        self._last_obstacle_distance: Optional[float] = None

    def reset(self) -> None:
        """重置内部状态。"""
        self._last_action = None
        self._last_position_error = None
        self._last_obstacle_distance = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> tuple[Dict[str, float], Dict[str, float]]:
        """
        计算奖励组件。

        Args:
            state_dict: 状态字典（包含 position_error, velocity_error, attitude 等）
            action: 当前动作
            energy_monitor: 能量监控器（可选）

        Returns:
            reward_components: 奖励组件字典
            info: 详细信息字典
        """
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # 1. 位置跟踪（综合奖励：误差 + 进步）
        reward_components['position_tracking'], pos_info = self._compute_position_tracking(
            state_dict
        )
        info.update(pos_info)

        # 2. 速度跟踪
        reward_components['velocity_tracking'] = self._compute_velocity_tracking(state_dict)

        # 3. 姿态跟踪（pitch + yaw + 稳定性）
        reward_components['attitude_tracking'], att_info = self._compute_attitude_tracking(
            state_dict
        )
        info.update(att_info)

        # 4. 控制质量（平滑度 + 效率）
        smoothness, energy_ctl = self._compute_control_quality(action)
        reward_components['smoothness'] = smoothness
        info['smoothness_raw'] = smoothness
        info['control_efficiency'] = energy_ctl

        # 5. 能量效率
        if energy_monitor is not None:
            reward_components['energy'] = energy_monitor.calculate_energy_reward()
        else:
            reward_components['energy'] = 0.0

        # 6. 避障
        if 'sensor_readings' in state_dict:
            reward_components['obstacle_avoidance'], obs_info = self._compute_obstacle_avoidance_sensor(
                state_dict['sensor_readings']
            )
            info.update(obs_info)
        elif 'obstacle_distance' in state_dict:
            # 使用简化的距离避障（参考 TT_OA）
            reward_components['obstacle_avoidance'], obs_info = self._compute_obstacle_avoidance_distance(
                state_dict
            )
            info.update(obs_info)
        else:
            reward_components['obstacle_avoidance'] = 0.0

        # 7. 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -100.0
            info['collision_penalty'] = -100.0
        else:
            reward_components['collision'] = 0.0

        # 8. 轨迹完成奖励
        if state_dict.get('trajectory_complete', False):
            reward_components['completion'] = self.completion_bonus
            info['completion_bonus'] = self.completion_bonus
        else:
            reward_components['completion'] = 0.0

        # 更新状态
        self._last_action = np.array(action, copy=True)

        return reward_components, info

    def _compute_position_tracking(self, state_dict: Dict[str, Any]) -> tuple[float, Dict[str, float]]:
        """
        计算位置跟踪奖励（综合）。

        组成：
            - 位置误差惩罚（tanh 归一化，参考 TT_OA）
            - 进步奖励（相对上一步的改进）
        """
        info = {}

        # 位置误差
        position_error = state_dict.get('position_error', np.zeros(3))
        if isinstance(position_error, np.ndarray):
            pos_norm = float(np.linalg.norm(position_error))
        else:
            pos_norm = float(position_error)

        # 使用 tanh 归一化到 [-1, 0]，参考 TT_OA
        position_penalty = -np.tanh(pos_norm / self.position_scale) * self.k_position
        info['position_error'] = pos_norm
        info['position_penalty'] = position_penalty

        # 进步奖励（相对上一步的改进）
        progress_reward = 0.0
        if self._last_position_error is not None:
            improvement = self._last_position_error - pos_norm
            progress_reward = np.clip(improvement * self.k_progress, -1.0, 1.0)
            info['progress_reward'] = progress_reward
        self._last_position_error = pos_norm

        total = position_penalty + progress_reward
        return total, info

    def _compute_velocity_tracking(self, state_dict: Dict[str, Any]) -> float:
        """
        计算速度跟踪奖励。

        惩罚速度误差（相对于期望速度）
        """
        velocity_error = state_dict.get('velocity_error', np.zeros(3))
        if isinstance(velocity_error, np.ndarray):
            vel_norm = float(np.linalg.norm(velocity_error))
        else:
            vel_norm = float(velocity_error)

        # 使用 tanh 归一化
        velocity_penalty = -np.tanh(vel_norm / self.velocity_scale) * self.k_velocity
        return velocity_penalty

    def _compute_attitude_tracking(self, state_dict: Dict[str, Any]) -> tuple[float, Dict[str, float]]:
        """
        计算姿态跟踪奖励（参考 TT_OA）。

        组成：
            - Pitch 误差奖励（cos 函数）
            - Yaw 误差奖励（cos 函数）
            - Roll/Pitch 稳定性惩罚
            - Yaw rate 稳定性惩罚
        """
        info = {}

        # Pitch 跟踪（参考 TT_OA）
        pitch_error = state_dict.get('pitch_error', 0.0)
        pitch_reward = np.cos(pitch_error) * self.k_pitch  # [0, k_pitch]
        info['pitch_error'] = float(pitch_error)
        info['pitch_reward'] = pitch_reward

        # Yaw 跟踪（参考 TT_OA）
        yaw_error = state_dict.get('yaw_error', 0.0)
        yaw_reward = np.cos(yaw_error) * self.k_yaw  # [0, k_yaw]
        info['yaw_error'] = float(yaw_error)
        info['yaw_reward'] = yaw_reward

        # 姿态稳定性（roll, pitch）
        roll = state_dict.get('roll', 0.0)
        pitch = state_dict.get('pitch', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 2:
            roll = attitude[0]
            pitch = attitude[1]

        attitude_penalty = -(roll ** 2 + pitch ** 2) * self.k_attitude_stability
        info['attitude_stability_penalty'] = attitude_penalty

        # Yaw rate 稳定性
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        yaw_rate_penalty = -(yaw_rate ** 2) * self.k_yaw_rate
        info['yaw_rate_penalty'] = yaw_rate_penalty

        total = pitch_reward + yaw_reward + attitude_penalty + yaw_rate_penalty
        return total, info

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

    def _compute_obstacle_avoidance_sensor(self, sensor_readings: np.ndarray) -> tuple[float, Dict[str, float]]:
        """
        计算避障奖励（基于传感器读数）。

        Args:
            sensor_readings: 传感器读数数组 [vertical_sensors, horizontal_sensors]

        Returns:
            obstacle_reward: 避障奖励
            info: 详细信息
        """
        info = {}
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
            obstacle_reward = 0.0
        else:
            obstacle_reward = -reward_colav / sensor_suite_correction

        info['obstacle_sensor_penalty'] = obstacle_reward
        return obstacle_reward, info

    def _compute_obstacle_avoidance_distance(self, state_dict: Dict[str, Any]) -> tuple[float, Dict[str, float]]:
        """
        计算避障奖励（基于距离，参考 TT_OA）。

        奖励机制：
            - 距离 < safe_distance: 指数惩罚（越近惩罚越大）
            - 距离 >= safe_distance: 小额奖励
            - 远离障碍物: 额外进步奖励
        """
        info = {}
        obstacle_distance = state_dict.get('obstacle_distance', float('inf'))
        info['obstacle_distance'] = float(obstacle_distance)

        if obstacle_distance == float('inf'):
            return 0.0, info

        # 参考 TT_OA 的避障奖励设计
        if obstacle_distance < self.safe_distance:
            # 距离障碍物越近，惩罚越大（指数惩罚）
            obstacle_reward = -np.exp(-obstacle_distance / self.safe_distance)
            info['obstacle_proximity_penalty'] = obstacle_reward
        else:
            # 保持安全距离，给予小额奖励
            obstacle_reward = 0.1
            info['obstacle_safety_reward'] = obstacle_reward

        # 进步奖励（鼓励远离障碍物）
        if self._last_obstacle_distance is not None:
            distance_improvement = obstacle_distance - self._last_obstacle_distance
            if distance_improvement > 0 and obstacle_distance < self.safe_distance * 2:
                progress_reward = 0.5 * distance_improvement
                obstacle_reward += progress_reward
                info['obstacle_progress_reward'] = progress_reward

        self._last_obstacle_distance = obstacle_distance

        return obstacle_reward, info

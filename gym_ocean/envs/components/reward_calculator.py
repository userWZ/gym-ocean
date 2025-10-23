"""
RewardCalculator - Handles reward computation for PathColav3d
"""

import numpy as np


class RewardCalculator:
    """
    管理奖励函数的计算

    负责:
    - 路径跟踪奖励
    - 任务完成奖励
    - 控制品质奖励
    - 运动稳定性奖励
    - 避障奖励
    """

    def __init__(self, config):
        """
        初始化奖励计算器

        Args:
            config: 包含以下键的配置字典:
                - k_cross_track: 横向误差权重
                - k_heading: 航向误差权重
                - k_pitch: 俯仰角误差权重
                - k_progress: 路径进度奖励权重
                - k_smoothness: 控制平滑性权重
                - k_control_efficiency: 控制效率权重
                - k_attitude: 姿态稳定性权重
                - k_yaw_rate: 偏航率权重
                - completion_bonus: 任务完成奖励
                - accept_rad: 目标接受半径
        """
        self.k_cross_track = config.get('k_cross_track', 1.0)
        self.k_heading = config.get('k_heading', 2.0)
        self.k_pitch = config.get('k_pitch', 2.0)
        self.k_progress = config.get('k_progress', 5.0)
        self.k_smoothness = config.get('k_smoothness', 0.1)
        self.k_control_efficiency = config.get('k_control_efficiency', 0.05)
        self.k_attitude = config.get('k_attitude', 0.1)
        self.k_yaw_rate = config.get('k_yaw_rate', 0.05)
        self.completion_bonus = config.get('completion_bonus', 100.0)
        self.accept_rad = config.get('accept_rad', 5.0)

        # 用于计算进度奖励
        self.prev_prog = 0.0

    def reset(self):
        """重置奖励计算器状态"""
        self.prev_prog = 0.0

    def compute_step_reward(self, vessel, path, e, chi_error, upsilon_error,
                           prog, action, past_actions, energy_monitor=None):
        """
        计算一个时间步的总奖励

        Args:
            vessel: AUV对象
            path: 路径对象
            e: 横向误差
            chi_error: 航向误差
            upsilon_error: 俯仰角误差
            prog: 路径进度
            action: 当前动作
            past_actions: 历史动作列表
            energy_monitor: 能量监控器（可选）

        Returns:
            step_reward: 即时奖励
            reward_components: 奖励分量字典
        """
        reward_components = {}

        # 1. 路径跟踪奖励
        reward_components['path_tracking'] = self.compute_path_tracking_reward(
            e, chi_error, upsilon_error, prog
        )

        # 2. 任务完成奖励
        reward_components['completion'] = self.compute_completion_reward(vessel, path)

        # 3. 控制品质奖励
        reward_components['control_quality'] = self.compute_control_quality_reward(
            action, past_actions, energy_monitor
        )

        # 4. 运动稳定性奖励
        reward_components['motion_stability'] = self.compute_motion_stability_reward(vessel)

        # 计算总奖励
        step_reward = sum(reward_components.values())

        return step_reward, reward_components

    def compute_path_tracking_reward(self, e, chi_error, upsilon_error, prog):
        """
        计算路径跟踪性能奖励

        Args:
            e: 横向误差
            chi_error: 航向误差
            upsilon_error: 俯仰角误差
            prog: 当前路径进度

        Returns:
            float: 路径跟踪奖励
        """
        # 横向误差奖励
        cross_track_reward = -(e**2) * self.k_cross_track

        # 航向误差奖励
        heading_reward = -(chi_error**2) * self.k_heading

        # 俯仰角误差奖励
        pitch_reward = -(upsilon_error**2) * self.k_pitch

        # 路径进度奖励
        if hasattr(self, 'prev_prog'):
            progress = max(0, prog - self.prev_prog)
            progress_reward = progress * self.k_progress
        else:
            progress_reward = 0.0
        self.prev_prog = prog

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def compute_completion_reward(self, vessel, path):
        """
        计算任务完成奖励

        Args:
            vessel: AUV对象
            path: 路径对象

        Returns:
            float: 完成奖励
        """
        if path:
            distance_to_target = np.linalg.norm(path.get_endpoint() - vessel.position)
            if distance_to_target < self.accept_rad:
                return self.completion_bonus
        return 0.0

    def compute_control_quality_reward(self, action, past_actions, energy_monitor=None):
        """
        计算控制品质奖励（平滑性）

        Args:
            action: 当前动作
            past_actions: 历史动作列表
            energy_monitor: 能量监控器（可选）

        Returns:
            float: 控制品质奖励
        """
        # 控制平滑性奖励
        smoothness_reward = 0.0
        if len(past_actions) > 0:
            action_change = np.linalg.norm(action - past_actions[-1])
            smoothness_reward = -action_change * self.k_smoothness

        # 控制效率奖励
        control_magnitude = np.sum(action**2)
        efficiency_reward = -control_magnitude * self.k_control_efficiency

        # 能量效率奖励（可选）
        energy_reward = 0.0
        if energy_monitor is not None:
            energy_reward = energy_monitor.calculate_energy_reward()

        return smoothness_reward + efficiency_reward + energy_reward

    def compute_motion_stability_reward(self, vessel):
        """
        计算运动稳定性奖励

        Args:
            vessel: AUV对象

        Returns:
            float: 运动稳定性奖励
        """
        # 姿态稳定性
        roll = vessel.roll
        pitch = vessel.pitch
        yaw_rate = vessel.angular_velocity[2]

        attitude_penalty = -(roll**2 + pitch**2) * self.k_attitude
        yaw_rate_penalty = -yaw_rate**2 * self.k_yaw_rate

        return attitude_penalty + yaw_rate_penalty

    def penalize_obstacle_closeness(self, sensor_readings, sonar_range, sensor_span, sensor_suite):
        """
        计算避障奖励（基于传感器读数）

        Args:
            sensor_readings: 传感器读数数组
            sonar_range: 声纳范围
            sensor_span: 传感器扫描范围 [horizontal_deg, vertical_deg]
            sensor_suite: 传感器阵列大小 (horizontal, vertical)

        Returns:
            float: 避障奖励（负值表示惩罚）
        """
        reward_colav = 0
        sensor_suite_correction = 0
        gamma_c = sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        # 计算传感器扫描角度
        horizontal_angles = np.linspace(
            -sensor_span[0] / 2, sensor_span[0] / 2, sensor_suite[0]
        )
        vertical_angles = np.linspace(
            -sensor_span[1] / 2, sensor_span[1] / 2, sensor_suite[1]
        )

        # 对每个传感器方向计算惩罚
        for i, horizontal_angle in enumerate(horizontal_angles):
            horizontal_factor = (1 - (abs(horizontal_angle) / horizontal_angles[-1]))
            for j, vertical_angle in enumerate(vertical_angles):
                vertical_factor = (1 - (abs(vertical_angle) / vertical_angles[-1]))
                beta = vertical_factor * horizontal_factor + epsilon
                sensor_suite_correction += beta
                # 距离越近惩罚越大
                reward_colav += (
                    beta * (1 / (gamma_c * max(1 - sensor_readings[j, i], epsilon_closeness)**2))
                )**2

        return -reward_colav / sensor_suite_correction
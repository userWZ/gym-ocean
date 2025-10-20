"""
ObservationManager - Handles all observation-related logic for PathColav3d
"""

import numpy as np
import skimage.measure


class ObservationManager:
    """
    管理环境观测值的生成和处理

    负责:
    - 状态观测的归一化
    - 传感器数据的整合
    - 能量数据的观测（可选）
    - 观测向量的组装
    """

    def __init__(self, config):
        """
        初始化观测管理器

        Args:
            config: 包含以下键的配置字典:
                - n_obs_states: 状态观测维度
                - n_obs_errors: 误差观测维度
                - n_obs_inputs: 输入观测维度
                - sensor_input_size: 传感器输入维度 (height, width)
                - enable_energy_constraint: 是否启用能量约束
        """
        self.n_obs_states = config['n_obs_states']
        self.n_obs_errors = config['n_obs_errors']
        self.n_obs_inputs = config['n_obs_inputs']
        self.sensor_input_size = config['sensor_input_size']
        self.enable_energy_constraint = config.get('enable_energy_constraint', True)

        # 计算观测空间总维度
        energy_obs_size = 3 if self.enable_energy_constraint else 0
        self.n_observations = (self.n_obs_states + self.n_obs_errors +
                              self.n_obs_inputs +
                              self.sensor_input_size[0] * self.sensor_input_size[1] +
                              energy_obs_size)

        # 传感器配置
        self.sensor_suite = config.get('sensor_suite', (15, 15))
        self.update_sensor_step = config.get('update_sensor_step', 1)

        # 用于下采样的缓存
        self.sonar_observations = np.zeros(self.sensor_input_size, dtype=float)

    def get_observation_space_size(self):
        """返回观测空间维度"""
        return self.n_observations

    def observe(self, vessel, nu_c, chi_error, upsilon_error,
                sensor_readings, total_t_steps, energy_monitor=None):
        """
        生成当前环境的观测向量

        Args:
            vessel: AUV对象
            nu_c: 海流速度向量 [u_c, v_c, w_c]
            chi_error: 航向误差
            upsilon_error: 俯仰角误差
            sensor_readings: 传感器读数数组
            total_t_steps: 当前时间步数
            energy_monitor: 能量监控器对象（可选）

        Returns:
            obs: 归一化的观测向量 (n_observations,)
        """
        obs = np.zeros((self.n_observations,), dtype=np.float32)

        # 1. AUV状态观测 (0-11)
        obs[0] = np.clip(vessel.relative_velocity[0] / 2, -1, 1)      # 前向速度
        obs[1] = np.clip(vessel.relative_velocity[1] / 0.3, -1, 1)    # 横向速度
        obs[2] = np.clip(vessel.relative_velocity[2] / 0.3, -1, 1)    # 垂直速度
        obs[3] = np.clip(vessel.roll / np.pi, -1, 1)                  # 横滚角
        obs[4] = np.clip(vessel.pitch / np.pi, -1, 1)                 # 俯仰角
        obs[5] = np.clip(vessel.heading / np.pi, -1, 1)               # 航向角
        obs[6] = np.clip(vessel.angular_velocity[0] / 1.2, -1, 1)     # 横滚角速度
        obs[7] = np.clip(vessel.angular_velocity[1] / 0.4, -1, 1)     # 俯仰角速度
        obs[8] = np.clip(vessel.angular_velocity[2] / 0.4, -1, 1)     # 偏航角速度

        # 2. 海流观测 (9-11)
        obs[9] = np.clip(nu_c[0] / 1, -1, 1)    # 海流北向分量
        obs[10] = np.clip(nu_c[1] / 1, -1, 1)   # 海流东向分量
        obs[11] = np.clip(nu_c[2] / 1, -1, 1)   # 海流垂向分量

        # 3. 路径跟踪误差 (12-13)
        obs[12] = chi_error       # 航向误差
        obs[13] = upsilon_error   # 俯仰角误差

        # 4. 传感器观测数据 (14 onwards)
        # 下采样传感器数据
        if total_t_steps % self.update_sensor_step == 0:
            self.sonar_observations = self._downsample_sensor_data(sensor_readings)

        sensor_end_idx = 14 + self.sensor_input_size[0] * self.sensor_input_size[1]
        obs[14:sensor_end_idx] = self.sonar_observations.flatten()

        # 5. 能量消耗观测（可选）
        if self.enable_energy_constraint and energy_monitor is not None:
            energy_start_idx = sensor_end_idx
            obs[energy_start_idx] = np.clip(
                energy_monitor.get_current_power() / 100.0, -1, 1
            )
            obs[energy_start_idx + 1] = np.clip(
                energy_monitor.get_total_energy() / 10000.0, -1, 1
            )
            obs[energy_start_idx + 2] = np.clip(
                energy_monitor.get_energy_efficiency(), -1, 1
            )

        return obs.astype(np.float32)

    def _downsample_sensor_data(self, sensor_readings):
        """
        下采样传感器数据到目标尺寸

        Args:
            sensor_readings: 原始传感器读数 (sensor_suite[0], sensor_suite[1])

        Returns:
            downsampled: 下采样后的数据 (sensor_input_size[0], sensor_input_size[1])
        """
        target_size = (self.sensor_input_size[0], self.sensor_input_size[1])
        current_size = sensor_readings.shape

        if target_size == current_size:
            # 无需下采样
            return sensor_readings
        else:
            # 使用最大值池化下采样
            block_size = (current_size[0] // target_size[0],
                         current_size[1] // target_size[1])
            return skimage.measure.block_reduce(sensor_readings, block_size, np.max)
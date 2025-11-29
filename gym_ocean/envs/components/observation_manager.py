"""
ObservationManager - Handles all observation-related logic for PathColav3d
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .sonar_feature_extractor import SonarFeatureExtractor, SonarFeatureConfig


@dataclass
class ObservationNormalizationConfig:
    """
    观测归一化配置参数。

    将魔法数字提取为可配置的常量，提高代码可读性和可维护性。
    """
    # 速度归一化系数 (m/s)
    surge_velocity_max: float = 2.0      # 前向速度最大值
    sway_velocity_max: float = 0.3       # 横向速度最大值
    heave_velocity_max: float = 0.3      # 垂直速度最大值

    # 角速度归一化系数 (rad/s)
    roll_rate_max: float = 1.2           # 横滚角速度最大值
    pitch_rate_max: float = 0.4          # 俯仰角速度最大值
    yaw_rate_max: float = 0.4            # 偏航角速度最大值

    # 海流速度归一化系数 (m/s)
    current_velocity_max: float = 1.0    # 海流速度分量最大值

    # 能量归一化系数
    power_max: float = 100.0             # 最大功率 (W)
    energy_max: float = 10000.0          # 最大累计能量 (J)


class ObservationManager:
    """
    管理环境观测值的生成和处理

    负责:
    - 状态观测的归一化
    - 传感器数据的整合 (原始网格或特征提取)
    - 能量数据的观测（可选）
    - 观测向量的组装

    支持两种声纳观测模式:
    - 'raw': 原始声纳网格 (默认15x15=225维)
    - 'features': 提取的语义特征 (20维，包含障碍物和地形信息)
    """

    # 默认归一化配置
    DEFAULT_NORM_CONFIG = ObservationNormalizationConfig()

    def __init__(self, config, norm_config: Optional[ObservationNormalizationConfig] = None):
        """
        初始化观测管理器

        Args:
            config: 包含以下键的配置字典:
                - n_obs_states: 状态观测维度
                - n_obs_errors: 误差观测维度
                - n_obs_inputs: 输入观测维度
                - sensor_input_size: 传感器输入维度 (height, width)
                - enable_energy_constraint: 是否启用能量约束
                - observe_current: 是否观测海流速度 (默认True)
                - sonar_mode: 声纳模式 'raw' 或 'features' (默认'raw')
                - sonar_range: 声纳最大探测距离
                - sensor_span: 传感器扫描范围 [h_deg, v_deg]
            norm_config: 可选的归一化配置，使用默认值如果未提供
        """
        self.n_obs_states = config['n_obs_states']
        self.n_obs_errors = config['n_obs_errors']
        self.n_obs_inputs = config['n_obs_inputs']
        self.sensor_input_size = config['sensor_input_size']
        self.enable_energy_constraint = config.get('enable_energy_constraint', True)
        self.observe_current = config.get('observe_current', True)

        # 声纳模式配置
        self.sonar_mode = config.get('sonar_mode', 'raw')
        self.sonar_range = config.get('sonar_range', 30.0)
        self.sensor_span = config.get('sensor_span', [120, 40])
        self.step_size = config.get('step_size', 0.1)

        # 归一化配置
        self.norm = norm_config if norm_config is not None else self.DEFAULT_NORM_CONFIG

        # 初始化声纳特征提取器 (如果使用特征模式)
        self.sonar_feature_extractor = None
        if self.sonar_mode == 'features':
            self.sonar_feature_extractor = SonarFeatureExtractor(
                SonarFeatureConfig(max_obstacle_distance=self.sonar_range)
            )

        # 计算观测空间总维度
        energy_obs_size = 3 if self.enable_energy_constraint else 0
        current_obs_size = 3 if self.observe_current else 0

        if self.sonar_mode == 'features':
            sonar_obs_size = SonarFeatureExtractor.N_TOTAL_FEATURES  # 20
        else:
            sonar_obs_size = self.sensor_input_size[0] * self.sensor_input_size[1]  # 225

        self.sonar_obs_size = sonar_obs_size
        self.n_observations = (self.n_obs_states + self.n_obs_errors +
                              current_obs_size + sonar_obs_size + energy_obs_size)

        # 传感器配置
        self.sensor_suite = config.get('sensor_suite', (15, 15))
        self.update_sensor_step = config.get('update_sensor_step', 1)

        # 用于下采样的缓存
        self.sonar_observations = np.zeros(self.sensor_input_size, dtype=float)

    def get_observation_space_size(self):
        """返回观测空间维度"""
        return self.n_observations

    def reset(self):
        """重置内部状态 (新episode时调用)"""
        self.sonar_observations = np.zeros(self.sensor_input_size, dtype=float)
        if self.sonar_feature_extractor is not None:
            self.sonar_feature_extractor.reset()

    def observe(self, vessel, nu_c, chi_error, upsilon_error,
                sensor_readings, total_t_steps, energy_monitor=None,
                terrain=None):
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
            terrain: 地形对象（特征模式需要）

        Returns:
            obs: 归一化的观测向量 (n_observations,)
        """
        obs = np.zeros((self.n_observations,), dtype=np.float32)
        norm = self.norm  # 使用配置的归一化参数
        idx = 0

        # 1. AUV状态观测 (9维)
        # 线速度
        obs[idx] = np.clip(vessel.relative_velocity[0] / norm.surge_velocity_max, -1, 1)
        obs[idx + 1] = np.clip(vessel.relative_velocity[1] / norm.sway_velocity_max, -1, 1)
        obs[idx + 2] = np.clip(vessel.relative_velocity[2] / norm.heave_velocity_max, -1, 1)
        # 姿态角
        obs[idx + 3] = np.clip(vessel.roll / np.pi, -1, 1)
        obs[idx + 4] = np.clip(vessel.pitch / np.pi, -1, 1)
        obs[idx + 5] = np.clip(vessel.heading / np.pi, -1, 1)
        # 角速度
        obs[idx + 6] = np.clip(vessel.angular_velocity[0] / norm.roll_rate_max, -1, 1)
        obs[idx + 7] = np.clip(vessel.angular_velocity[1] / norm.pitch_rate_max, -1, 1)
        obs[idx + 8] = np.clip(vessel.angular_velocity[2] / norm.yaw_rate_max, -1, 1)
        idx += 9

        # 2. 海流观测 (可选, 3维)
        if self.observe_current:
            obs[idx] = np.clip(nu_c[0] / norm.current_velocity_max, -1, 1)
            obs[idx + 1] = np.clip(nu_c[1] / norm.current_velocity_max, -1, 1)
            obs[idx + 2] = np.clip(nu_c[2] / norm.current_velocity_max, -1, 1)
            idx += 3

        # 3. 路径跟踪误差 (2维)
        obs[idx] = chi_error       # 航向误差
        obs[idx + 1] = upsilon_error   # 俯仰角误差
        idx += 2

        # 4. 声纳观测数据 (raw: 225维, features: 20维)
        if self.sonar_mode == 'features' and self.sonar_feature_extractor is not None:
            # 特征提取模式
            sonar_features = self.sonar_feature_extractor.extract_features(
                sensor_readings=sensor_readings,
                vessel_position=vessel.position,
                vessel_attitude=vessel.attitude,
                terrain=terrain,
                sonar_range=self.sonar_range,
                sensor_span=self.sensor_span,
                dt=self.step_size
            )
            obs[idx:idx + self.sonar_obs_size] = sonar_features
        else:
            # 原始网格模式
            if total_t_steps % self.update_sensor_step == 0:
                self.sonar_observations = self._downsample_sensor_data(sensor_readings)
            obs[idx:idx + self.sonar_obs_size] = self.sonar_observations.flatten()

        idx += self.sonar_obs_size

        # 5. 能量消耗观测（可选, 3维）
        if self.enable_energy_constraint and energy_monitor is not None:
            obs[idx] = np.clip(
                energy_monitor.get_current_power() / norm.power_max, -1, 1
            )
            obs[idx + 1] = np.clip(
                energy_monitor.get_total_energy() / norm.energy_max, -1, 1
            )
            obs[idx + 2] = np.clip(
                energy_monitor.get_energy_efficiency(), -1, 1
            )

        return obs.astype(np.float32)

    def _downsample_sensor_data(self, sensor_readings):
        """
        下采样传感器数据到目标尺寸（使用纯 NumPy 实现最大值池化）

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

        # 使用纯 NumPy 实现最大值池化
        block_h = current_size[0] // target_size[0]
        block_w = current_size[1] // target_size[1]

        # 裁剪到可整除的尺寸
        trimmed_h = target_size[0] * block_h
        trimmed_w = target_size[1] * block_w
        trimmed = sensor_readings[:trimmed_h, :trimmed_w]

        # 重塑为 (target_h, block_h, target_w, block_w) 然后取每个块的最大值
        reshaped = trimmed.reshape(target_size[0], block_h, target_size[1], block_w)
        return reshaped.max(axis=(1, 3))

"""
观测构建工具函数。

提供归一化和常用观测构建的辅助函数，供任务环境使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class NormalizationConfig:
    """观测归一化配置。"""
    # 速度归一化系数 (m/s)
    surge_velocity_max: float = 2.0
    sway_velocity_max: float = 0.3
    heave_velocity_max: float = 0.3
    
    # 角速度归一化系数 (rad/s)
    roll_rate_max: float = 1.2
    pitch_rate_max: float = 0.4
    yaw_rate_max: float = 0.4
    
    # 海流速度归一化系数 (m/s)
    current_velocity_max: float = 1.0
    
    # 能量归一化系数
    power_max: float = 100.0
    energy_max: float = 10000.0


# 默认归一化配置
DEFAULT_NORM = NormalizationConfig()


def normalize_vehicle_state(vessel, norm: NormalizationConfig = DEFAULT_NORM) -> np.ndarray:
    """
    归一化载具状态观测 (9维)。
    
    包含: 线速度(3) + 姿态角(3) + 角速度(3)
    
    Returns:
        9维归一化观测向量
    """
    obs = np.zeros(9, dtype=np.float32)
    
    # 线速度
    obs[0] = np.clip(vessel.relative_velocity[0] / norm.surge_velocity_max, -1, 1)
    obs[1] = np.clip(vessel.relative_velocity[1] / norm.sway_velocity_max, -1, 1)
    obs[2] = np.clip(vessel.relative_velocity[2] / norm.heave_velocity_max, -1, 1)
    
    # 姿态角
    obs[3] = np.clip(vessel.roll / np.pi, -1, 1)
    obs[4] = np.clip(vessel.pitch / np.pi, -1, 1)
    obs[5] = np.clip(vessel.heading / np.pi, -1, 1)
    
    # 角速度
    obs[6] = np.clip(vessel.angular_velocity[0] / norm.roll_rate_max, -1, 1)
    obs[7] = np.clip(vessel.angular_velocity[1] / norm.pitch_rate_max, -1, 1)
    obs[8] = np.clip(vessel.angular_velocity[2] / norm.yaw_rate_max, -1, 1)
    
    return obs


def normalize_current_velocity(
    current_velocity: np.ndarray,
    norm: NormalizationConfig = DEFAULT_NORM
) -> np.ndarray:
    """
    归一化海流速度观测 (3维)。
    
    Returns:
        3维归一化观测向量
    """
    return np.clip(current_velocity[:3] / norm.current_velocity_max, -1, 1).astype(np.float32)


def normalize_heading_errors(chi_error: float, upsilon_error: float) -> np.ndarray:
    """
    归一化航向误差观测 (2维)。
    
    Args:
        chi_error: 航向误差 (已归一化到 [-1, 1])
        upsilon_error: 俯仰误差 (已归一化到 [-1, 1])
    
    Returns:
        2维归一化观测向量
    """
    return np.array([chi_error, upsilon_error], dtype=np.float32)


def normalize_energy_state(
    energy_monitor,
    norm: NormalizationConfig = DEFAULT_NORM
) -> np.ndarray:
    """
    归一化能量状态观测 (3维)。
    
    Returns:
        3维归一化观测向量 (power, energy, efficiency)
    """
    if energy_monitor is None:
        return np.zeros(3, dtype=np.float32)
    
    return np.array([
        np.clip(energy_monitor.get_current_power() / norm.power_max, -1, 1),
        np.clip(energy_monitor.get_total_energy() / norm.energy_max, -1, 1),
        np.clip(energy_monitor.get_energy_efficiency(), -1, 1),
    ], dtype=np.float32)


def downsample_sonar(
    sensor_readings: np.ndarray,
    target_size: tuple = (15, 15)
) -> np.ndarray:
    """
    下采样声纳数据到目标尺寸（最大值池化）。
    
    Args:
        sensor_readings: 原始传感器读数
        target_size: 目标尺寸 (height, width)
    
    Returns:
        下采样后的数据
    """
    current_size = sensor_readings.shape
    
    if target_size == current_size:
        return sensor_readings.flatten().astype(np.float32)
    
    block_h = current_size[0] // target_size[0]
    block_w = current_size[1] // target_size[1]
    
    trimmed_h = target_size[0] * block_h
    trimmed_w = target_size[1] * block_w
    trimmed = sensor_readings[:trimmed_h, :trimmed_w]
    
    reshaped = trimmed.reshape(target_size[0], block_h, target_size[1], block_w)
    downsampled = reshaped.max(axis=(1, 3))
    
    return downsampled.flatten().astype(np.float32)


def process_sonar(
    sensor_readings: np.ndarray,
    downsample: bool = False,
    target_size: tuple = (8, 8)
) -> np.ndarray:
    """
    处理声纳数据，根据配置决定是否下采样。
    
    Args:
        sensor_readings: 原始传感器读数
        downsample: 是否下采样
        target_size: 下采样目标尺寸 (height, width)
    
    Returns:
        处理后的声纳数据（展平后的一维数组）
    """
    if downsample:
        return downsample_sonar(sensor_readings, target_size)
    return sensor_readings.flatten().astype(np.float32)

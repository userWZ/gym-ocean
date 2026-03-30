"""
观测构建工具函数。

提供归一化和常用观测构建的辅助函数，供任务环境使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

_PI = float(np.pi)
_HALF_PI = float(np.pi / 2)


@dataclass
class NormalizationConfig:
    """
    观测归一化配置。

    默认值兼顾 NTNU (U_max=2.0 m/s) 和 Remus100 (U_max=2.5 m/s, angular clip=2.0 rad/s)。
    如需为特定载具微调，可通过构造参数覆盖。
    """
    # 速度归一化系数 (m/s)
    surge_velocity_max: float = 2.5
    sway_velocity_max: float = 0.5
    heave_velocity_max: float = 0.5

    # 姿态角归一化系数 (rad)
    # roll/yaw 的物理范围为 [-π, π]；pitch 正常运行范围为 [-π/2, π/2]
    roll_angle_max: float = _PI
    pitch_angle_max: float = _HALF_PI
    yaw_angle_max: float = _PI

    # 角速度归一化系数 (rad/s)
    roll_rate_max: float = 2.0
    pitch_rate_max: float = 1.0
    yaw_rate_max: float = 1.0

    # 海流速度归一化系数 (m/s)
    current_velocity_max: float = 1.0

    # 能量归一化系数
    power_max: float = 100.0
    energy_max: float = 10000.0
    efficiency_max: float = 2.0


# 默认归一化配置
DEFAULT_NORM = NormalizationConfig()


def normalize_vehicle_state(vessel, norm: NormalizationConfig = DEFAULT_NORM) -> np.ndarray:
    """
    归一化载具状态观测 (9维)。

    包含: 线速度(3) + 姿态角(3) + 角速度(3)

    Returns:
        9维归一化观测向量，各分量 ∈ [-1, 1]
    """
    obs = np.zeros(9, dtype=np.float32)

    # 线速度 (体坐标系，相对于水)
    obs[0] = np.clip(vessel.relative_velocity[0] / norm.surge_velocity_max, -1, 1)
    obs[1] = np.clip(vessel.relative_velocity[1] / norm.sway_velocity_max, -1, 1)
    obs[2] = np.clip(vessel.relative_velocity[2] / norm.heave_velocity_max, -1, 1)

    # 姿态角
    obs[3] = np.clip(vessel.roll / norm.roll_angle_max, -1, 1)
    obs[4] = np.clip(vessel.pitch / norm.pitch_angle_max, -1, 1)
    obs[5] = np.clip(vessel.heading / norm.yaw_angle_max, -1, 1)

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
        chi_error: 航向误差 (rad, 由 ssa 包裹到 [-π, π])
        upsilon_error: 俯仰误差 (rad, 由 ssa 包裹到 [-π, π])

    Returns:
        2维归一化观测向量，各分量 ∈ [-1, 1]
    """
    return np.array([
        np.clip(chi_error / np.pi, -1, 1),
        np.clip(upsilon_error / np.pi, -1, 1),
    ], dtype=np.float32)


def normalize_energy_state(
    energy_monitor,
    norm: NormalizationConfig = DEFAULT_NORM
) -> np.ndarray:
    """
    归一化能量状态观测 (3维)。

    Returns:
        3维归一化观测向量 (power, energy, efficiency)，各分量 ∈ [0, 1]
    """
    if energy_monitor is None:
        return np.zeros(3, dtype=np.float32)

    return np.array([
        np.clip(energy_monitor.get_current_power() / norm.power_max, 0, 1),
        np.clip(energy_monitor.get_total_energy() / norm.energy_max, 0, 1),
        np.clip(energy_monitor.get_energy_efficiency() / norm.efficiency_max, 0, 1),
    ], dtype=np.float32)



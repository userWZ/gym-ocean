"""
观测构建工具函数。

提供观测值提取和物理范围定义。环境只返回原始物理值，
归一化由训练侧（VecNormalize / FixedScaleWrapper）负责。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

_PI = float(np.pi)
_HALF_PI = float(np.pi / 2)


@dataclass
class ObsBounds:
    """一段观测的物理范围。"""
    low: np.ndarray
    high: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.low)


@dataclass
class PhysicalRanges:
    """
    各观测量的物理范围常量。

    默认值兼顾 NTNU (U_max=2.0 m/s) 和 Remus100 (U_max=2.5 m/s, angular clip=2.0 rad/s)。
    """

    # 速度 (m/s)
    surge_velocity_max: float = 2.5
    sway_velocity_max: float = 0.5
    heave_velocity_max: float = 0.5

    # 姿态角 (rad)
    roll_angle_max: float = _PI
    pitch_angle_max: float = _HALF_PI
    yaw_angle_max: float = _PI

    # 角速度 (rad/s)
    roll_rate_max: float = 2.0
    pitch_rate_max: float = 2.0
    yaw_rate_max: float = 2.0

    # 海流速度 (m/s)
    current_velocity_max: float = 1.0

    # 能量
    power_max: float = 100.0
    energy_max: float = 10000.0
    efficiency_max: float = 2.0

    # ---------- bounds 属性 ----------

    @property
    def vehicle_state_bounds(self) -> ObsBounds:
        """vehicle_state 9D 的物理范围。"""
        high = np.array([
            self.surge_velocity_max, self.sway_velocity_max, self.heave_velocity_max,
            self.roll_angle_max, self.pitch_angle_max, self.yaw_angle_max,
            self.roll_rate_max, self.pitch_rate_max, self.yaw_rate_max,
        ], dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def current_velocity_bounds(self) -> ObsBounds:
        """current_velocity 3D 的物理范围。"""
        high = np.full(3, self.current_velocity_max, dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def heading_errors_bounds(self) -> ObsBounds:
        """heading_errors 2D 的物理范围 (rad)。"""
        high = np.array([_PI, _PI], dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def energy_state_bounds(self) -> ObsBounds:
        """energy_state 3D 的物理范围。"""
        return ObsBounds(
            low=np.zeros(3, dtype=np.float32),
            high=np.array([self.power_max, self.energy_max, self.efficiency_max], dtype=np.float32),
        )


DEFAULT_RANGES = PhysicalRanges()


def build_vehicle_state(vessel) -> np.ndarray:
    """提取载具状态观测 (9D)：线速度(3) + 姿态角(3) + 角速度(3)。"""
    return np.array([
        vessel.relative_velocity[0],
        vessel.relative_velocity[1],
        vessel.relative_velocity[2],
        vessel.roll,
        vessel.pitch,
        vessel.heading,
        vessel.angular_velocity[0],
        vessel.angular_velocity[1],
        vessel.angular_velocity[2],
    ], dtype=np.float32)


def build_current_velocity(current_velocity: np.ndarray) -> np.ndarray:
    """提取海流速度观测 (3D, NED m/s)。"""
    return np.asarray(current_velocity[:3], dtype=np.float32)


def build_heading_errors(chi_error: float, upsilon_error: float) -> np.ndarray:
    """提取航向误差观测 (2D, rad)。"""
    return np.array([chi_error, upsilon_error], dtype=np.float32)


def build_energy_state(energy_monitor) -> np.ndarray:
    """提取能量状态观测 (3D)：power(W) + energy(J) + efficiency。"""
    if energy_monitor is None:
        return np.zeros(3, dtype=np.float32)
    return np.array([
        energy_monitor.get_current_power(),
        energy_monitor.get_total_energy(),
        energy_monitor.get_energy_efficiency(),
    ], dtype=np.float32)

"""
观测构建工具。

提供：
- 各组件的观测值提取函数（build_*）
- 各组件的物理范围定义（ObsBounds / ObsSegment / PhysicalRanges）

环境只返回原始物理值，归一化由训练侧（VecNormalize / FixedScaleWrapper）负责。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

_PI = float(np.pi)
_HALF_PI = float(np.pi / 2)


# ================================================================
#  数据结构
# ================================================================

@dataclass
class ObsBounds:
    """一段观测的物理范围。"""
    low: np.ndarray
    high: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.low)


@dataclass
class ObsSegment:
    """一段命名观测：物理范围 + 运行时构建函数。"""

    name: str
    bounds: ObsBounds
    build: Callable[[], np.ndarray]


def unbounded(dim: int) -> ObsBounds:
    """返回维度为 dim 的无界观测范围。"""
    return ObsBounds(
        low=np.full(dim, -np.inf, dtype=np.float32),
        high=np.full(dim, np.inf, dtype=np.float32),
    )


def nonneg_unbounded(dim: int) -> ObsBounds:
    """返回维度为 dim 的非负无界观测范围。"""
    return ObsBounds(
        low=np.zeros(dim, dtype=np.float32),
        high=np.full(dim, np.inf, dtype=np.float32),
    )


@dataclass
class PhysicalRanges:
    """各观测量的默认物理范围常量。

    兼顾 NTNU (U_max=2.0 m/s) 和 Remus100 (U_max=2.5 m/s)。
    """

    surge_velocity_max: float = 2.5
    sway_velocity_max: float = 0.5
    heave_velocity_max: float = 0.5

    roll_angle_max: float = _PI
    pitch_angle_max: float = _HALF_PI
    yaw_angle_max: float = _PI

    roll_rate_max: float = 2.0
    pitch_rate_max: float = 2.0
    yaw_rate_max: float = 2.0

    current_velocity_max: float = 1.0

    power_max: float = 100.0
    energy_max: float = 10000.0
    efficiency_max: float = 100.0

    @property
    def vehicle_state_bounds(self) -> ObsBounds:
        """载具状态 9D 范围。"""
        high = np.array([
            self.surge_velocity_max, self.sway_velocity_max,
            self.heave_velocity_max,
            self.roll_angle_max, self.pitch_angle_max, self.yaw_angle_max,
            self.roll_rate_max, self.pitch_rate_max, self.yaw_rate_max,
        ], dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def current_velocity_bounds(self) -> ObsBounds:
        """海流速度 3D 范围。"""
        high = np.full(3, self.current_velocity_max, dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def heading_errors_bounds(self) -> ObsBounds:
        """航向误差 2D 范围 (rad)。"""
        high = np.array([_PI, _PI], dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def energy_state_bounds(self) -> ObsBounds:
        """能量状态 3D 范围。"""
        return ObsBounds(
            low=np.zeros(3, dtype=np.float32),
            high=np.array([
                self.power_max, self.energy_max, self.efficiency_max,
            ], dtype=np.float32),
        )


DEFAULT_RANGES = PhysicalRanges()


# ================================================================
#  观测值构建函数
# ================================================================

def build_vehicle_state(vessel) -> np.ndarray:
    """载具状态 (9D)：体坐标系速度(3) + 姿态角(3) + 角速度(3)。"""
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


def build_current_observation(current, vehicle_position) -> np.ndarray:
    """海流速度 (3D, NED m/s)；无海流时返回零向量。"""
    if current is not None:
        return np.asarray(
            current.get_velocity(vehicle_position)[:3], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def build_fls_observation(fls, sonar_ranges) -> np.ndarray:
    """FLS 前视声纳观测；无回波数据时返回最大量程。"""
    if sonar_ranges is not None:
        return fls.to_observation(sonar_ranges)
    return np.full(fls.n_beams, fls.config.max_range, dtype=np.float32)


def build_dvl_observation(dvl, vehicle, terrain, np_random=None) -> np.ndarray:
    """DVL 底跟踪观测。np_random 为 None 时不加噪声。"""
    return dvl.to_observation(vehicle, terrain, np_random)


def build_heading_errors(chi_error: float, upsilon_error: float) -> np.ndarray:
    """航向误差 (2D, rad)。"""
    return np.array([chi_error, upsilon_error], dtype=np.float32)


def build_energy_state(energy_monitor) -> np.ndarray:
    """能量状态 (3D)：power(W) + energy(J) + efficiency。"""
    if energy_monitor is None:
        return np.zeros(3, dtype=np.float32)
    return np.array([
        energy_monitor.get_current_power(),
        energy_monitor.get_total_energy(),
        energy_monitor.get_energy_efficiency(),
    ], dtype=np.float32)


# ================================================================
#  组件 bounds 查询
# ================================================================

def component_bounds(
    component: str,
    *,
    fls=None,
    dvl=None,
) -> Optional[ObsBounds]:
    """按组件名返回物理范围。

    静态组件（vehicle / current / energy）直接返回 DEFAULT_RANGES，
    传感器组件（fls / dvl）从传感器实例获取。
    """
    if component == 'vehicle':
        return DEFAULT_RANGES.vehicle_state_bounds
    elif component == 'current':
        return DEFAULT_RANGES.current_velocity_bounds
    elif component == 'fls' and fls is not None:
        return fls.observation_bounds
    elif component == 'dvl' and dvl is not None:
        return dvl.observation_bounds
    elif component == 'energy':
        return DEFAULT_RANGES.energy_state_bounds
    return None

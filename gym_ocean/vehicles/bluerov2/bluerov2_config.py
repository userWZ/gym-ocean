"""
BlueROV2 Heavy configuration.

参数主要参考开源 Gazebo 模型 `clydemcqueen/bluerov2_gz` 中的
BlueROV2 Heavy 资产，并转换到 gym-ocean 当前的坐标/接口约定。
"""

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


def _default_thruster_positions() -> np.ndarray:
    """BlueROV2 Heavy 8 个推进器相对质心的位置（m）。"""
    return np.array([
        [0.14, -0.092, 0.0],
        [0.14, 0.092, 0.0],
        [-0.14, -0.092, 0.0],
        [-0.14, 0.092, 0.0],
        [0.118, -0.215, 0.064],
        [0.118, 0.215, 0.064],
        [-0.118, -0.215, 0.064],
        [-0.118, 0.215, 0.064],
    ], dtype=float)


def _default_thruster_directions() -> np.ndarray:
    """BlueROV2 Heavy 推进器单位推力方向。"""
    root2 = np.sqrt(2.0)
    return np.array([
        [-1.0 / root2, -1.0 / root2, 0.0],
        [-1.0 / root2, 1.0 / root2, 0.0],
        [1.0 / root2, -1.0 / root2, 0.0],
        [1.0 / root2, 1.0 / root2, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
    ], dtype=float)


@dataclass
class BlueROV2HeavyConfig:
    """BlueROV2 Heavy 载具参数。"""

    # 基本尺寸与质量
    length: float = 0.457
    width: float = 0.575
    height: float = 0.254
    mass: float = 13.0
    rho: float = 1000.0
    g: float = 9.81

    # 重心/浮心（与开源 Gazebo 模型一致）
    center_of_gravity: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.011], dtype=float)
    )
    center_of_buoyancy: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.06], dtype=float)
    )
    buoyancy_factor: float = 1.01

    # 转动惯量
    inertia: np.ndarray = field(
        default_factory=lambda: np.diag([0.26, 0.23, 0.37]).astype(float)
    )

    # 阻尼（对角近似）
    linear_damping: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=float))
    quadratic_damping: np.ndarray = field(
        default_factory=lambda: np.array([58.42, 55.137, 124.818, 4.0, 4.0, 4.0], dtype=float)
    )

    # 推进器布局
    thruster_positions: np.ndarray = field(default_factory=_default_thruster_positions)
    thruster_directions: np.ndarray = field(default_factory=_default_thruster_directions)
    max_thrust_per_thruster: float = 20.0
    thruster_time_constant: float = 0.15

    # 数值仿真与安全
    step_size: float = 0.1
    safety_radius: float = 0.35

    # 初始状态
    initial_position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    initial_attitude: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    initial_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    initial_angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    # 简化能耗模型
    base_power: float = 35.0
    thruster_power_coeff: float = 22.0
    control_change_coeff: float = 8.0

    def __post_init__(self) -> None:
        array_fields = (
            "center_of_gravity",
            "center_of_buoyancy",
            "inertia",
            "linear_damping",
            "quadratic_damping",
            "thruster_positions",
            "thruster_directions",
            "initial_position",
            "initial_attitude",
            "initial_velocity",
            "initial_angular_velocity",
        )
        for field_name in array_fields:
            value = getattr(self, field_name)
            if not isinstance(value, np.ndarray):
                setattr(self, field_name, np.asarray(value, dtype=float))

        self.center_of_gravity = self.center_of_gravity.astype(float)
        self.center_of_buoyancy = self.center_of_buoyancy.astype(float)
        self.inertia = self.inertia.astype(float).reshape(3, 3)
        self.linear_damping = self.linear_damping.astype(float).reshape(6,)
        self.quadratic_damping = self.quadratic_damping.astype(float).reshape(6,)
        self.thruster_positions = self.thruster_positions.astype(float).reshape(-1, 3)
        self.thruster_directions = self.thruster_directions.astype(float).reshape(-1, 3)
        self.initial_position = self.initial_position.astype(float).reshape(3,)
        self.initial_attitude = self.initial_attitude.astype(float).reshape(3,)
        self.initial_velocity = self.initial_velocity.astype(float).reshape(3,)
        self.initial_angular_velocity = self.initial_angular_velocity.astype(float).reshape(3,)

        if self.thruster_positions.shape[0] != self.thruster_directions.shape[0]:
            raise ValueError("thruster_positions 与 thruster_directions 数量必须一致")

    @property
    def thruster_count(self) -> int:
        """推进器数量。"""
        return int(self.thruster_positions.shape[0])

    @property
    def W(self) -> float:
        """重力。"""
        return self.mass * self.g

    @property
    def B(self) -> float:
        """浮力。"""
        return self.W * self.buoyancy_factor

    @property
    def Ix(self) -> float:
        return float(self.inertia[0, 0])

    @property
    def Iy(self) -> float:
        return float(self.inertia[1, 1])

    @property
    def Iz(self) -> float:
        return float(self.inertia[2, 2])

    def to_dict(self) -> Dict[str, Any]:
        """转换为普通字典。"""
        return {
            "length": self.length,
            "width": self.width,
            "height": self.height,
            "mass": self.mass,
            "rho": self.rho,
            "g": self.g,
            "step_size": self.step_size,
            "safety_radius": self.safety_radius,
            "max_thrust_per_thruster": self.max_thrust_per_thruster,
            "thruster_count": self.thruster_count,
        }

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "BlueROV2HeavyConfig":
        """从字典构造配置。"""
        params = cfg.copy()
        array_fields = (
            "center_of_gravity",
            "center_of_buoyancy",
            "inertia",
            "linear_damping",
            "quadratic_damping",
            "thruster_positions",
            "thruster_directions",
            "initial_position",
            "initial_attitude",
            "initial_velocity",
            "initial_angular_velocity",
        )
        for field_name in array_fields:
            if field_name in params:
                params[field_name] = np.asarray(params[field_name], dtype=float)
        return cls(**params)

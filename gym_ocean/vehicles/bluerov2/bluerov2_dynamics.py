"""
BlueROV2 Heavy simplified 6-DOF dynamics.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ...utils import geomutils
from .bluerov2_config import BlueROV2HeavyConfig


class BlueROV2HeavyDynamics:
    """BlueROV2 Heavy 的简化 6-DOF 刚体动力学。"""

    def __init__(self, config: BlueROV2HeavyConfig):
        self.config = config
        self.mass_matrix = np.diag([
            config.mass,
            config.mass,
            config.mass,
            config.Ix,
            config.Iy,
            config.Iz,
        ]).astype(float)
        self.inv_mass_matrix = np.diag(1.0 / np.diag(self.mass_matrix))
        self.allocation_matrix = self._build_allocation_matrix()

    def _build_allocation_matrix(self) -> np.ndarray:
        """由推进器位置与方向构造 6xN 推进器分配矩阵。"""
        columns = []
        for position, direction in zip(
            self.config.thruster_positions,
            self.config.thruster_directions,
        ):
            unit_direction = direction / max(np.linalg.norm(direction), 1e-8)
            moment = np.cross(position, unit_direction)
            columns.append(np.hstack([unit_direction, moment]))
        return np.column_stack(columns)

    def compute_thruster_wrench(self, thruster_forces: np.ndarray) -> np.ndarray:
        """将推进器力映射为体坐标 6D wrench。"""
        return self.allocation_matrix @ np.asarray(thruster_forces, dtype=float)

    def compute_damping(self, nu_r: np.ndarray) -> np.ndarray:
        """计算对角线线性/二次阻尼。"""
        lin = self.config.linear_damping * nu_r
        quad = self.config.quadratic_damping * np.abs(nu_r) * nu_r
        return -(lin + quad)

    def compute_restoring_forces(self, eta: np.ndarray) -> np.ndarray:
        """根据重力/浮力与重浮心偏置计算恢复力。"""
        roll, pitch, yaw = eta[3], eta[4], eta[5]
        rotation = geomutils.Rzyx(roll, pitch, yaw)

        gravity_world = np.array([0.0, 0.0, -self.config.W], dtype=float)
        buoyancy_world = np.array([0.0, 0.0, self.config.B], dtype=float)

        gravity_body = rotation.T @ gravity_world
        buoyancy_body = rotation.T @ buoyancy_world

        net_force = gravity_body + buoyancy_body
        net_moment = (
            np.cross(self.config.center_of_gravity, gravity_body)
            + np.cross(self.config.center_of_buoyancy, buoyancy_body)
        )
        return np.hstack([net_force, net_moment])

    def dynamics(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        thruster_forces: np.ndarray,
        current_velocity: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算状态导数。"""
        eta = np.asarray(eta, dtype=float)
        nu = np.asarray(nu, dtype=float)
        thruster_forces = np.asarray(thruster_forces, dtype=float)

        nu_c = np.zeros(6, dtype=float)
        if current_velocity is not None:
            current_velocity = np.asarray(current_velocity, dtype=float)
            nu_c[: min(6, current_velocity.shape[0])] = current_velocity[:6]

        nu_r = nu - nu_c

        tau_thruster = self.compute_thruster_wrench(thruster_forces)
        tau_damping = self.compute_damping(nu_r)
        tau_restoring = self.compute_restoring_forces(eta)
        tau_total = tau_thruster + tau_damping + tau_restoring

        linear_velocity = nu[0:3]
        angular_velocity = nu[3:6]

        linear_force = tau_total[0:3]
        angular_moment = tau_total[3:6]

        linear_acc = linear_force / self.config.mass - np.cross(angular_velocity, linear_velocity)
        angular_acc = np.linalg.solve(
            self.config.inertia,
            angular_moment - np.cross(angular_velocity, self.config.inertia @ angular_velocity),
        )

        eta_dot = geomutils.J(eta) @ nu
        nu_dot = np.hstack([linear_acc, angular_acc])
        return eta_dot, nu_dot

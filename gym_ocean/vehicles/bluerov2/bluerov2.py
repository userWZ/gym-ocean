"""
BlueROV2 Heavy vehicle implementation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from ...utils import geomutils
from ..integrators import RK4Integrator
from ..vehicle import Vehicle
from .bluerov2_actuators import BlueROV2HeavyActuators
from .bluerov2_config import BlueROV2HeavyConfig
from .bluerov2_dynamics import BlueROV2HeavyDynamics

logger = logging.getLogger(__name__)


class BlueROV2Heavy(Vehicle):
    """BlueROV2 Heavy 的悬停/全驱动载具模型。"""

    def __init__(
        self,
        config: Optional[BlueROV2HeavyConfig] = None,
        initial_state: Optional[np.ndarray] = None,
    ):
        if config is None:
            config = BlueROV2HeavyConfig()
        if isinstance(config, dict):
            config = BlueROV2HeavyConfig.from_dict(config)

        self.bluerov2_config = config
        self.dynamics = BlueROV2HeavyDynamics(config)
        self.actuators = BlueROV2HeavyActuators(config)
        self.integrator = RK4Integrator()

        self._nu_c_body = np.zeros(6, dtype=float)
        self._last_command = np.zeros(config.thruster_count, dtype=float)
        self._last_thruster_forces = np.zeros(config.thruster_count, dtype=float)
        self.power_consumption = 0.0
        self.total_energy_consumed = 0.0
        self._episode_time = 0.0
        self._step_count = 0

        super().__init__(config, initial_state)

    def get_default_state(self) -> np.ndarray:
        cfg = self.bluerov2_config
        return np.hstack([
            cfg.initial_position,
            cfg.initial_attitude,
            cfg.initial_velocity,
            cfg.initial_angular_velocity,
        ])

    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """重置载具状态。"""
        if state is not None:
            state = np.asarray(state, dtype=float)
            if state.shape != (12,):
                raise ValueError("BlueROV2Heavy reset 需要 12 维状态向量")
            self._state = state.copy()
        else:
            self._state = self.get_default_state()

        self._nu_c_body.fill(0.0)
        self._last_command.fill(0.0)
        self._last_thruster_forces.fill(0.0)
        self.power_consumption = 0.0
        self.total_energy_consumed = 0.0
        self._episode_time = 0.0
        self._step_count = 0
        self.actuators.reset()
        return self._state.copy()

    def step(
        self,
        action: np.ndarray,
        dt: float,
        current_velocity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """执行单步动力学积分。"""
        action = self.validate_action(action)
        if dt is None:
            dt = self.bluerov2_config.step_size

        self.actuators.set_controls(action)
        thruster_forces = self.actuators.update(dt)
        self._last_command = self.actuators.levels.copy()
        self._last_thruster_forces = thruster_forces.copy()

        self._nu_c_body.fill(0.0)
        if current_velocity is not None:
            current_velocity = np.asarray(current_velocity, dtype=float)
            self._nu_c_body[: min(6, current_velocity.shape[0])] = current_velocity[:6]

        def state_dot(state: np.ndarray, _unused: Any) -> np.ndarray:
            eta = state[0:6]
            nu = state[6:12]
            eta_dot, nu_dot = self.dynamics.dynamics(
                eta,
                nu,
                thruster_forces,
                current_velocity=self._nu_c_body,
            )
            return np.hstack([eta_dot, nu_dot])

        new_state = self.integrator.step(
            f=state_dot,
            y=self._state,
            h=dt,
            u=None,
        )

        if not np.isfinite(new_state).all():
            logger.warning("BlueROV2Heavy 出现无效状态，速度清零并保持位置")
            new_state = self._state.copy()
            new_state[6:12] = 0.0

        new_state[0:3] = np.clip(new_state[0:3], -1e4, 1e4)
        new_state[3:6] = np.array([geomutils.ssa(angle) for angle in new_state[3:6]])
        new_state[6:9] = np.clip(new_state[6:9], -5.0, 5.0)
        new_state[9:12] = np.clip(new_state[9:12], -4.0, 4.0)

        self._state = new_state
        self._update_energy(dt)
        self._episode_time += dt
        self._step_count += 1
        return self._state.copy()

    def _update_energy(self, dt: float) -> None:
        normalized_forces = np.abs(self._last_thruster_forces) / max(
            self.bluerov2_config.max_thrust_per_thruster,
            1e-6,
        )
        propulsion_power = (
            np.sum(normalized_forces ** 1.5) * self.bluerov2_config.thruster_power_coeff
        )
        control_power = (
            self.actuators.control_change ** 2
        ) * self.bluerov2_config.control_change_coeff
        self.power_consumption = (
            self.bluerov2_config.base_power + propulsion_power + control_power
        )
        self.total_energy_consumed += self.power_consumption * dt

    @property
    def action_spec(self) -> Dict[str, Any]:
        """8 推进器对称控制，适合悬停与 6-DOF 机动。"""
        dim = self.bluerov2_config.thruster_count
        return {
            "dim": dim,
            "low": -np.ones(dim, dtype=float),
            "high": np.ones(dim, dtype=float),
            "channels": [f"thruster_{i + 1}" for i in range(dim)],
            "auto_channels": [],
        }

    def validate_action(self, action: np.ndarray) -> np.ndarray:
        """裁剪到推进器归一化范围。"""
        action = np.asarray(action, dtype=float)
        if action.shape != (self.bluerov2_config.thruster_count,):
            raise ValueError(
                f"BlueROV2Heavy 需要 {self.bluerov2_config.thruster_count} 维动作，收到 {action.shape}"
            )
        return np.clip(action, -1.0, 1.0)

    def reset_energy_tracking(self) -> None:
        """重置能量统计。"""
        self.power_consumption = 0.0
        self.total_energy_consumed = 0.0

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    @property
    def position(self) -> np.ndarray:
        return self._state[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return geomutils.body_to_world_velocity(
            self._state[6:9],
            self._state[3],
            self._state[4],
            self._state[5],
        )

    @property
    def linear_velocity(self) -> np.ndarray:
        return self._state[6:9].copy()

    @property
    def attitude(self) -> np.ndarray:
        return self._state[3:6].copy()

    @property
    def angular_velocity(self) -> np.ndarray:
        return self._state[9:12].copy()

    @property
    def relative_velocity(self) -> np.ndarray:
        return self._state[6:9] - self._nu_c_body[:3]

    @property
    def relative_speed(self) -> float:
        return float(np.linalg.norm(self.relative_velocity))

    @property
    def roll(self) -> float:
        return float(self._state[3])

    @property
    def pitch(self) -> float:
        return float(self._state[4])

    @property
    def heading(self) -> float:
        return float(self._state[5])

    @property
    def yaw(self) -> float:
        return self.heading

    @property
    def chi(self) -> float:
        return float(geomutils.compute_course_angle(self.velocity))

    @property
    def upsilon(self) -> float:
        return float(geomutils.compute_path_angle(self.velocity))

    @property
    def mass(self) -> float:
        return float(self.bluerov2_config.mass)

    @property
    def length(self) -> float:
        return float(self.bluerov2_config.length)

    @property
    def thruster_forces(self) -> np.ndarray:
        return self._last_thruster_forces.copy()

    @property
    def allocation_matrix(self) -> np.ndarray:
        return self.dynamics.allocation_matrix.copy()

    def get_transform_matrix(self) -> np.ndarray:
        return geomutils.Rzyx(*self.attitude)

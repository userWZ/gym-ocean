"""
TT-OA AUV Vehicle implementation.

Wraps the TT_OA dynamics into the gym-ocean Vehicle interface while keeping
the standard 12D state:
    state = [x, y, z, phi, theta, psi, u, v, w, p, q, r]
    action = [thrust (0~1), rudder (-1~1), elevator (-1~1)]
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..vehicle import Vehicle
from ..integrators import RK4Integrator
from ...utils import geomutils
from .tt_auv_config import TTAUVConfig
from .tt_auv_dynamics import TTAUVDynamics
from .tt_auv_actuators import TTAUVActuators

logger = logging.getLogger(__name__)


class TTAUV(Vehicle):
    """TT-OA based AUV vehicle."""

    def __init__(
        self,
        config: Optional[TTAUVConfig] = None,
        initial_state: Optional[np.ndarray] = None
    ):
        if config is None:
            config = TTAUVConfig()
        if isinstance(config, dict):
            config = TTAUVConfig.from_dict(config)

        self.tt_config = config
        self.dynamics = TTAUVDynamics(config)
        self.integrator = RK4Integrator()
        self.actuators = TTAUVActuators(config)
        self._current_velocity = np.zeros(6)
        self._last_command = np.zeros(3)
        self.power_consumption = 0.0
        self.total_energy_consumed = 0.0
        self._episode_time = 0.0
        self._step_count = 0

        super().__init__(config, initial_state)

        self.safety_radius = self.tt_config.safety_radius

    # ------------------------------------------------------------------ #
    # State management
    # ------------------------------------------------------------------ #
    def get_default_state(self) -> np.ndarray:
        cfg = self.tt_config
        return np.hstack([
            cfg.initial_position,
            cfg.initial_attitude,
            cfg.initial_velocity,
            cfg.initial_angular_velocity,
        ])

    def reset(
        self,
        state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Reset vehicle state."""
        if state is not None:
            state = np.asarray(state, dtype=float)
            if state.shape[0] != 12:
                raise ValueError(
                    f"Invalid state dimension: {state.shape[0]}. "
                    "Expected 12D state vector [x,y,z,phi,theta,psi,u,v,w,p,q,r]"
                )
            self._state = state.copy()
        else:
            self._state = self.get_default_state()

        self._current_velocity = np.zeros(6)
        self._last_command = np.zeros(3)
        self.total_energy_consumed = 0.0
        self.power_consumption = 0.0
        self._episode_time = 0.0
        self._step_count = 0
        self.actuators.reset()

        return self._state.copy()

    # ------------------------------------------------------------------ #
    # Dynamics update
    # ------------------------------------------------------------------ #
    def step(
        self,
        action: np.ndarray,
        dt: float,
        current_velocity: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Advance one simulation step using TT_OA dynamics."""
        action = np.asarray(action, dtype=float)
        action = self.validate_action(action)

        if dt is None:
            dt = self.tt_config.step_size

        self.actuators.set_controls(action)
        self.actuators.update(dt)
        thrust = self.actuators.thrust
        delta_r = self.actuators.rudder
        delta_s = self.actuators.elevator
        delta = np.array([delta_r, 0.0, delta_s])

        eta = self._state[0:6]
        nu = self._state[6:12]

        if current_velocity is None:
            nu_c = np.zeros(6)
        else:
            nu_c = np.zeros(6)
            nu_c[:len(current_velocity)] = current_velocity[:6]
        self._current_velocity = nu_c

        def nu_dot_fn(nu_state: np.ndarray, _external: Any) -> np.ndarray:
            return self.dynamics.compute_nu_dot(
                eta=eta,
                nu=nu_state,
                delta=delta,
                thrust=thrust,
                current_velocity=nu_c,
            )

        nu_new = self.integrator.step(f=nu_dot_fn, y=nu, h=dt, u=None)
        eta_dot = self.dynamics.compute_eta_dot(eta, nu_new).flatten()
        eta_new = eta + eta_dot * dt

        # TT_OA model keeps roll at zero
        eta_new[3] = 0.0
        nu_new[3] = 0.0

        eta_new[4] = geomutils.ssa(eta_new[4])
        eta_new[5] = geomutils.ssa(eta_new[5])

        # Simple position clamp to avoid numerical blow-up
        eta_new[0:3] = np.clip(eta_new[0:3], -1e4, 1e4)

        self._state = np.hstack([eta_new, nu_new])
        self._last_command = np.array([thrust, delta_r, delta_s])

        self._update_energy(action, dt)
        self._episode_time += dt
        self._step_count += 1

        if not np.isfinite(self._state).all():
            logger.warning("Invalid state detected in TT AUV, resetting velocities to zero")
            self._state[6:12] = 0.0

        return self._state.copy()

    # ------------------------------------------------------------------ #
    # Helpers and utilities
    # ------------------------------------------------------------------ #
    def _update_energy(self, action: np.ndarray, dt: float) -> None:
        control_effort = float(np.linalg.norm(action[1:]))
        thrust_span = max(self.tt_config.thrust_max - self.tt_config.thrust_min, 1e-6)
        thrust_ratio = float(np.clip((self.actuators.thrust - self.tt_config.thrust_min) / thrust_span, 0.0, 1.0))
        self.power_consumption = (
            self.tt_config.base_power
            + (thrust_ratio ** 2) * self.tt_config.thrust_power_coeff
            + (control_effort ** 2) * self.tt_config.control_power_coeff
        )
        self.total_energy_consumed += self.power_consumption * dt

    @property
    def action_spec(self) -> Dict[str, Any]:
        """欠驱动鱼雷型 AUV：3 通道 [thrust, rudder, elevator]。"""
        return {
            'dim': 3,
            'low': np.array([0.0, -1.0, -1.0]),
            'high': np.array([1.0, 1.0, 1.0]),
            'channels': ['thrust', 'rudder', 'elevator'],
            'auto_channels': [0],
        }

    def validate_action(self, action: np.ndarray) -> np.ndarray:
        """Clip actions to thrust[0,1] and control surfaces[-1,1]."""
        validated = np.array([
            np.clip(action[0], 0.0, 1.0),
            np.clip(action[1], -1.0, 1.0),
            np.clip(action[2], -1.0, 1.0),
        ])
        return validated

    # ------------------- Read-only properties ------------------- #
    @property
    def position(self) -> np.ndarray:
        return self._state[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        """NED 世界系 3D 绝对速度 [vx, vy, vz] (m/s)。"""
        body_vel = self._state[6:9]
        roll, pitch, yaw = self._state[3], self._state[4], self._state[5]
        return geomutils.body_to_world_velocity(body_vel, roll, pitch, yaw)

    @property
    def attitude(self) -> np.ndarray:
        return self._state[3:6].copy()

    @property
    def angular_velocity(self) -> np.ndarray:
        return self._state[9:12].copy()

    @property
    def linear_velocity(self) -> np.ndarray:
        return self._state[6:9].copy()

    @property
    def relative_velocity(self) -> np.ndarray:
        """体轴系相对水流线速度 [u_r, v_r, w_r] (m/s)，3D。"""
        return (self._state[6:9] - self._current_velocity[:3]).copy()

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
    def yaw(self) -> float:
        return float(self._state[5])

    @property
    def heading(self) -> float:
        return self.yaw

    @property
    def input(self) -> np.ndarray:
        return self._last_command.copy()

    @property
    def mass(self) -> float:
        return self.tt_config.mass

    @property
    def length(self) -> float:
        return self.tt_config.length

    # ------------------- Utility methods ------------------- #
    def get_transform_matrix(self) -> np.ndarray:
        return geomutils.Rzyx(*self.attitude)

    def reset_energy_tracking(self) -> None:
        self.power_consumption = 0.0
        self.total_energy_consumed = 0.0

    def get_energy_stats(self) -> Dict[str, float]:
        duration = max(self._episode_time, 1e-6)
        return {
            'total_energy': float(self.total_energy_consumed),
            'current_power': float(self.power_consumption),
            'average_power': float(self.total_energy_consumed / duration),
        }

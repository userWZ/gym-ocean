"""
NTNU AUV Model.

Complete vehicle model combining dynamics, actuators, and state management.
This model replicates the AUV3D class from gym_auv with the same behavior.

Reference: gym_auv/objects/auv3d.py
"""

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from .ntnu_config import NTNUConfig
from .ntnu_dynamics import NTNUDynamics, J, ssa
from .ntnu_actuators import NTNUActuators, NTNUEnergyModel
from ..integrators import RK45Integrator


class NTNU:
    """
    NTNU AUV vehicle model (from gym_auv).

    This class provides a complete AUV simulation including:
    - 6-DOF nonlinear dynamics
    - Actuator models with low-pass filtering
    - Energy consumption tracking
    - RK45 numerical integration

    Standard 12D State Vector:
        state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
        
        [0:3]  position [x, y, z] in NED frame (m)
        [3:6]  attitude [φ, θ, ψ] (roll, pitch, yaw) in radians
        [6:9]  linear velocity [u, v, w] in body frame (m/s)
        [9:12] angular velocity [p, q, r] in body frame (rad/s)
        
        Sub-vectors:
            eta (η) = state[0:6] = position + attitude
            nu (ν) = state[6:12] = linear_velocity + angular_velocity

    Action vector: [thrust, rudder, elevator]
        - thrust: [0, 1] -> [0, 14] N
        - rudder: [-1, 1] -> [-30°, 30°]
        - elevator: [-1, 1] -> [-30°, 30°]
    """

    def __init__(self, config: Optional[NTNUConfig] = None):
        """
        Initialize NTNU AUV.

        Args:
            config: Vehicle configuration (uses default if None)
        """
        self.config = config or NTNUConfig()

        # Initialize components
        self.dynamics = NTNUDynamics(self.config)
        self.actuators = NTNUActuators(self.config)
        self.energy_model = NTNUEnergyModel(self.config)

        # State: [x, y, z, φ, θ, ψ, u_r, v_r, w_r, p_r, q_r, r_r]
        # 注意：NTNU 以相对水流速度 ν_r 作为状态变量（区别于 Remus 的绝对速度 ν）
        self._state = np.zeros(12)
        self._position_dot = np.zeros(3)
        self._nu_c = np.zeros(6)  # 上一步的体轴系洋流速度，用于还原绝对速度

        # Initialize from config
        self.reset()

    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset vehicle to initial state.

        Standard 12D state vector: [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
            - [0:3]: position [x, y, z] in NED frame (m)
            - [3:6]: attitude [φ, θ, ψ] (roll, pitch, yaw) in radians
            - [6:9]: linear velocity [u, v, w] in body frame (m/s)
            - [9:12]: angular velocity [p, q, r] in body frame (rad/s)

        Args:
            state: 12D initial state vector. If None, use config defaults.

        Returns:
            12D state vector
        """
        if state is not None:
            state = np.asarray(state, dtype=float)
            if state.shape != (12,):
                raise ValueError(
                    f"Invalid state shape: {state.shape}. "
                    f"Expected 12D state vector [x,y,z,φ,θ,ψ,u,v,w,p,q,r]"
                )
            self._state = state.copy()
        else:
            # Use config defaults
            cfg = self.config
            init_eta = np.hstack([cfg.initial_position, cfg.initial_attitude])
            init_nu = np.hstack([cfg.initial_velocity, cfg.initial_angular_velocity])
            self._state = np.hstack([init_eta, init_nu])

        self._position_dot = np.zeros(3)
        self._nu_c = np.zeros(6)

        # Reset components
        self.actuators.reset()
        self.energy_model.reset()

        return self._state.copy()

    def step(
        self,
        action: np.ndarray,
        dt: float = None,
        nu_c: np.ndarray = None
    ) -> np.ndarray:
        """
        Advance simulation by one timestep.

        Args:
            action: Control action [thrust, rudder, elevator]
                    thrust: [0, 1], rudder: [-1, 1], elevator: [-1, 1]
            dt: Time step (optional, uses config.step_size)
            nu_c: Current velocity in body frame (optional)

        Returns:
            New state vector
        """
        if dt is None:
            dt = self.config.step_size

        if nu_c is None:
            nu_c = np.zeros(6)

        self._nu_c = nu_c.copy()

        # Compute actuator commands
        commands = self.actuators.compute_commands(action, dt)

        # Store commands for dynamics computation
        self.dynamics.set_input(commands)

        # Compute energy consumption
        self.energy_model.compute_power(
            commands[0],
            commands[1],
            commands[2],
            self.relative_speed,
            dt
        )

        self._state = RK45Integrator().step(
            f=lambda state, nc: self.dynamics.state_dot(state, nc),
            y=self._state,
            h=dt,
            u=nu_c
        )

        # Wrap angles to [-π, π]
        self._state[3] = ssa(self._state[3])  # roll
        self._state[4] = ssa(self._state[4])  # pitch
        self._state[5] = ssa(self._state[5])  # yaw

        # Compute position derivative for chi/upsilon calculation
        self._position_dot = self.dynamics.state_dot(self._state, nu_c)[0:3]

        return self._state.copy()

    def validate_action(self, action: np.ndarray) -> np.ndarray:
        """
        Validate and clip action to valid range.

        Args:
            action: Raw action [thrust, rudder, elevator]

        Returns:
            Clipped action
        """
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,):
            raise ValueError(f"NTNU action must have shape (3,), got {action.shape}")

        # Clip to valid ranges
        action[0] = np.clip(action[0], 0, 1)      # thrust
        action[1] = np.clip(action[1], -1, 1)     # rudder
        action[2] = np.clip(action[2], -1, 1)     # elevator

        return action

    # =========================================================================
    # Action Spec
    # =========================================================================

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

    # =========================================================================
    # State Properties
    # =========================================================================

    @property
    def state(self) -> np.ndarray:
        """Full 12D state vector."""
        return self._state.copy()

    @property
    def position(self) -> np.ndarray:
        """Position [x, y, z] in NED frame."""
        return self._state[0:3].copy()

    @property
    def attitude(self) -> np.ndarray:
        """Attitude [φ, θ, ψ] (roll, pitch, yaw)."""
        return self._state[3:6].copy()

    @property
    def velocity(self) -> np.ndarray:
        """NED 世界系 3D 绝对速度 [vx, vy, vz] (m/s)。

        NTNU 的 state[6:12] 存储的是 ν_r（体轴相对水流速度），
        需要加上 ν_c 还原绝对速度后再旋转到 NED 系。
        """
        nu_r = self._state[6:12]
        nu_abs = nu_r + self._nu_c
        eta = self._state[:6]
        eta_dot = J(eta) @ nu_abs
        return eta_dot[:3].copy()

    @property
    def linear_velocity(self) -> np.ndarray:
        """体轴系相对水流线速度 [u_r, v_r, w_r] (m/s)。

        注意：NTNU 以 ν_r 为状态变量，state[6:9] 即为相对水流速度，
        与 Remus100 的 state[6:9]（绝对速度 ν）含义不同。
        """
        return self._state[6:9].copy()

    @property
    def angular_velocity(self) -> np.ndarray:
        """体轴系相对角速度 [p_r, q_r, r_r] (rad/s)。

        NTNU 以 ν_r 为状态变量，state[9:12] 是相对角速度。
        """
        return self._state[9:12].copy()

    @property
    def relative_velocity(self) -> np.ndarray:
        """体轴系相对水流线速度 [u_r, v_r, w_r] (m/s)，3D。

        NTNU 以 ν_r 为状态变量，所以 linear_velocity 本身就是相对速度。
        """
        return self.linear_velocity

    @property
    def relative_speed(self) -> float:
        """Magnitude of linear velocity."""
        return float(np.linalg.norm(self.linear_velocity))

    @property
    def roll(self) -> float:
        """Roll angle (rad)."""
        return float(ssa(self._state[3]))

    @property
    def pitch(self) -> float:
        """Pitch angle (rad)."""
        return float(ssa(self._state[4]))

    @property
    def heading(self) -> float:
        """Yaw/heading angle (rad)."""
        return float(ssa(self._state[5]))

    @property
    def yaw(self) -> float:
        """Alias for heading."""
        return self.heading

    @property
    def chi(self) -> float:
        """
        Course angle (rad).

        The direction of velocity vector projected onto horizontal plane.
        """
        N_dot, E_dot, D_dot = self._position_dot
        return float(np.arctan2(E_dot, N_dot))

    @property
    def upsilon(self) -> float:
        """
        Flight path angle (rad).

        The angle between velocity vector and horizontal plane.
        """
        N_dot, E_dot, D_dot = self._position_dot
        return float(np.arctan2(-D_dot, np.sqrt(N_dot**2 + E_dot**2)))

    # =========================================================================
    # Actuator Properties
    # =========================================================================

    @property
    def thrust(self) -> float:
        """Current thrust (N)."""
        return self.actuators.thrust

    @property
    def rudder_angle(self) -> float:
        """Current rudder angle (rad)."""
        return self.actuators.rudder_angle

    @property
    def elevator_angle(self) -> float:
        """Current elevator angle (rad)."""
        return self.actuators.elevator_angle

    # =========================================================================
    # Energy Properties
    # =========================================================================

    @property
    def total_energy_consumed(self) -> float:
        """Total energy consumed (J)."""
        return self.energy_model.total_energy

    @property
    def power_consumption(self) -> float:
        """Current power consumption (W)."""
        if len(self.energy_model.power_history) > 0:
            return self.energy_model.power_history[-1]
        return 0.0

    def get_energy_stats(self) -> dict:
        """Get energy consumption statistics."""
        return self.energy_model.get_stats()
    
    def reset_energy_tracking(self) -> None:
        """
        Reset energy consumption tracking.
        
        Compatibility method for gym_auv code.
        """
        self.energy_model.reset()

    # =========================================================================
    # Configuration Properties
    # =========================================================================

    @property
    def safety_radius(self) -> float:
        """Safety radius for collision detection (m)."""
        return self.config.safety_radius

    @property
    def mass(self) -> float:
        """Vehicle mass (kg)."""
        return self.config.mass

    @property
    def length(self) -> float:
        """Vehicle length (m)."""
        return self.config.length

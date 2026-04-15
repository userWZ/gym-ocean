"""
Remus 100 AUV implementation based on Fossen's model.

High-fidelity 6-DOF underwater vehicle simulation based on:
- T. I. Fossen (2021). Handbook of Marine Craft Hydrodynamics and Motion Control.
- B. Allen et al. (2000). Propulsion system performance enhancements on REMUS AUVs.

Physical Specifications:
    - Length: 1.6 m
    - Diameter: 0.19 m  
    - Mass: ~31.9 kg
    - Max speed: 2.5 m/s @ 1525 rpm
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..vehicle import Vehicle
from ..integrators import RK45Integrator

from .remus100_config import Remus100Config
from .remus100_dynamics import Remus100Dynamics
from .remus100_actuators import Remus100Actuators
from ...utils import geomutils

# Module logger
logger = logging.getLogger(__name__)


class Remus100(Vehicle):
    """
    Complete Remus 100 AUV implementation.
    
    Integrates kinematics, dynamics, and actuator systems to provide
    a full 6-DOF underwater vehicle simulation based on Fossen's model.
    
    Standard 12D State Vector:
        state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
        
        [0:3]  position [x, y, z] in NED frame (m)
        [3:6]  attitude [φ, θ, ψ] (roll, pitch, yaw) in radians
        [6:9]  linear velocity [u, v, w] in body frame (m/s)
        [9:12] angular velocity [p, q, r] in body frame (rad/s)
        
        Sub-vectors:
            eta (η) = state[0:6] = position + attitude
            nu (ν) = state[6:12] = linear_velocity + angular_velocity
    
    Physical Specifications (Remus 100):
        - Length: 1.6 m
        - Diameter: 0.19 m
        - Mass: ~31.9 kg
        - Max speed: 2.5 m/s @ 1525 rpm
    """
    
    def __init__(
        self,
        config: Optional[Remus100Config] = None,
        initial_state: Optional[np.ndarray] = None
    ):
        """
        Initialize Remus 100 AUV.
        
        Args:
            config: Remus100 configuration (uses default if None)
            initial_state: Initial state vector (uses default if None)
        """
        # Use default config if not provided
        if config is None:
            config = Remus100Config()
        
        # Convert dict to Remus100Config if necessary
        if isinstance(config, dict):
            config = Remus100Config.from_dict(config)
        
        # Store remus config before parent init
        self.remus_config = config
        
        # Initialize parent
        super().__init__(config.to_dict(), initial_state)
        
        # Create subsystems
        self.dynamics = Remus100Dynamics(config)
        self.actuators = Remus100Actuators(config)

        # Create integrator
        self.integrator = RK45Integrator()

        # Safety radius for collision detection
        self.safety_radius = self.remus_config.safety_radius

        # Body-frame current velocity from last step (for relative_velocity)
        self._nu_c_body: np.ndarray = np.zeros(3)

        # Episode time tracking for energy statistics
        self._episode_time = 0.0
        self._step_count = 0
        
    def get_default_state(self) -> np.ndarray:
        """Get default initial state."""
        cfg = self.remus_config
        return np.hstack([
            cfg.initial_position,
            cfg.initial_attitude,
            cfg.initial_velocity,
            cfg.initial_angular_velocity,
        ])
    
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset AUV to initial state.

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
            state = np.asarray(state)
            if state.shape[0] != 12:
                raise ValueError(
                    f"Invalid state dimension: {state.shape[0]}. "
                    f"Expected 12D state vector [x,y,z,φ,θ,ψ,u,v,w,p,q,r]"
                )
            self._state = state.copy()
        else:
            self._state = self.get_default_state()
        
        # Reset subsystems
        self.actuators.reset()
        self._nu_c_body = np.zeros(3)
        
        # Reset time tracking
        self._episode_time = 0.0
        self._step_count = 0
        
        return self._state.copy()
    
    def step(
        self,
        action: np.ndarray,
        dt: float,
        current_velocity: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Update AUV state for one timestep using Fossen's dynamics.

        The ocean current affects the AUV through relative velocity:
        - Hydrodynamic forces (drag, lift) depend on velocity relative to water
        - v_relative = v_auv_body - v_current_body

        Args:
            action: Control input [thrust_cmd, rudder_cmd, elevator_cmd]
                   - thrust_cmd: [0, 1] maps to [0, max_rpm]
                   - rudder_cmd: [-1, 1] maps to [-max_rudder, max_rudder]
                   - elevator_cmd: [-1, 1] maps to [-max_stern, max_stern]
            dt: Timestep duration
            current_velocity: Ocean current velocity in body frame [u_c, v_c, w_c, 0, 0, 0] (m/s)
                             If None, assumes still water (no current)

        Returns:
            Updated state vector
        """
        # Set actuator commands
        n_cmd, delta_r_cmd, delta_s_cmd = self.actuators.set_controls(action)
        
        # Update actuator dynamics (first-order lag)
        self.actuators.update_actuator_dynamics(n_cmd, delta_r_cmd, delta_s_cmd, dt)
        
        # Extract state components
        eta = self._state[0:6]   # [x, y, z, phi, theta, psi]
        nu = self._state[6:12]   # [u, v, w, p, q, r]
        
        # Vehicle speed (for propeller model)
        U = np.linalg.norm(nu[0:3])
        
        # Relative velocity for hydrodynamics
        if current_velocity is not None:
            nu_c = current_velocity[:6]  # Ensure 6D
        else:
            nu_c = np.zeros(6)
        self._nu_c_body = nu_c[:3].copy()
        
        nu_r = nu - nu_c
        
        # Compute actuator forces/moments
        tau = self.actuators.compute_forces_moments(U, nu_r)
        
        # Define state derivative function for integrator
        # Integrator signature: f(state, external_params) -> state_dot
        # We pass tau and nu_c as external parameters
        def state_dot_func(state, params):
            """
            Compute state derivative.
            
            Args:
                state: 12D state [eta, nu]
                params: (tau, nu_c) - control forces and current velocity
            
            Returns:
                12D state derivative
            """
            tau_current, nu_c_current = params
            eta_current = state[0:6]
            nu_current = state[6:12]
            eta_dot, nu_dot = self.dynamics.dynamics(
                eta_current, nu_current, tau_current, nu_c_current
            )
            return np.hstack([eta_dot, nu_dot])
        
        # Integrate dynamics using RK45
        # Pass tau and nu_c as external parameters
        new_state = self.integrator.step(
            f=state_dot_func,
            y=self._state,
            h=dt,
            u=(tau, nu_c)  # External parameters
        )
        
        # Numerical stability check: detect NaN/Inf
        if not np.isfinite(new_state).all():
            # If state becomes invalid, keep previous state and zero velocities
            logger.warning(
                "Invalid state detected in Remus100 dynamics (NaN/Inf), "
                "resetting velocities to zero. State: %s", self._state
            )
            new_state = self._state.copy()
            new_state[6:12] = 0.0  # Zero out velocities

        # Clip position to reasonable bounds (within 10km cube)
        new_state[0:3] = np.clip(new_state[0:3], -10000, 10000)

        # Clip velocities to reasonable bounds
        # Linear: [-10, 10] m/s, Angular: [-2, 2] rad/s
        new_state[6:9] = np.clip(new_state[6:9], -10, 10)
        new_state[9:12] = np.clip(new_state[9:12], -2, 2)

        self._state = new_state

        # Wrap angles to [-pi, pi]
        self._state[3] = geomutils.ssa(self._state[3])  # roll
        self._state[4] = geomutils.ssa(self._state[4])  # pitch
        self._state[5] = geomutils.ssa(self._state[5])  # yaw

        # Update power consumption
        self.actuators.compute_power_consumption(dt)

        # Update episode time
        self._episode_time += dt
        self._step_count += 1

        return self._state
    
    @property
    def position(self) -> np.ndarray:
        """Get position [x, y, z] in NED frame."""
        return self._state[0:3]
    
    @property
    def velocity(self) -> np.ndarray:
        """NED 世界系 3D 绝对速度 [vx, vy, vz] (m/s)。

        Remus100 的 state[6:9] 是体轴绝对速度 ν，旋转到 NED 即可。
        """
        body_vel = self._state[6:9]
        roll, pitch, yaw = self.attitude
        return geomutils.body_to_world_velocity(body_vel, roll, pitch, yaw)
    
    @property
    def attitude(self) -> np.ndarray:
        """Get attitude [roll, pitch, yaw] in radians."""
        return self._state[3:6]
    
    @property
    def angular_velocity(self) -> np.ndarray:
        """体轴系绝对角速度 [p, q, r] (rad/s)。"""
        return self._state[9:12]
    
    @property
    def relative_velocity(self) -> np.ndarray:
        """体轴系相对水流线速度 [u_r, v_r, w_r] (m/s)，3D。

        Remus100 的 state[6:9] 是绝对速度 ν，需要显式减去 ν_c。
        """
        return self._state[6:9] - self._nu_c_body
    
    @property
    def chi(self) -> float:
        """Get course angle (heading)."""
        world_vel = self.velocity
        return geomutils.compute_course_angle(world_vel)
    
    @property
    def upsilon(self) -> float:
        """Get path angle (flight path angle)."""
        world_vel = self.velocity
        return geomutils.compute_path_angle(world_vel)
    
    @property
    def roll(self) -> float:
        """Get roll angle."""
        return self._state[3]
    
    @property
    def pitch(self) -> float:
        """Get pitch angle."""
        return self._state[4]
    
    @property
    def yaw(self) -> float:
        """Get yaw angle."""
        return self._state[5]
    
    @property
    def heading(self) -> float:
        """Get heading angle (alias for yaw)."""
        return self._state[5]
    
    @property
    def relative_speed(self) -> float:
        """Get speed in body frame."""
        return np.linalg.norm(self.relative_velocity)
    
    @property
    def input(self) -> np.ndarray:
        """Get current control inputs."""
        return np.array([
            self.actuators.thrust,
            self.actuators.rudder,
            self.actuators.elevator,
        ])
    
    def get_transform_matrix(self) -> np.ndarray:
        """Get rotation matrix from body to world frame."""
        roll, pitch, yaw = self.attitude
        return geomutils.Rzyx(roll, pitch, yaw)
    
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
        """
        Validate and clip action to physical limits.
        
        Args:
            action: Desired action [thrust_cmd, rudder_cmd, elevator_cmd]
            
        Returns:
            Valid action within constraints
        """
        validated = np.array([
            np.clip(action[0], 0.0, 1.0),
            np.clip(action[1], -1.0, 1.0),
            np.clip(action[2], -1.0, 1.0),
        ])
        return validated
    
    def reset_energy_tracking(self) -> None:
        """Reset energy consumption tracking."""
        self.actuators.reset()
    
    def get_energy_stats(self) -> Dict[str, float]:
        """Get energy consumption statistics."""
        actuator_state = self.actuators.get_state()
        return {
            'total_energy': actuator_state['total_energy'],
            'current_power': actuator_state['power'],
            'average_power': actuator_state['total_energy'] / max(1, self._episode_time),
        }
    
    @property
    def power_consumption(self) -> float:
        """Get current power consumption."""
        return self.actuators.current_power
    
    @property
    def total_energy_consumed(self) -> float:
        """Get total energy consumed."""
        return self.actuators.total_energy

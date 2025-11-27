"""
AUV base class - integrates all AUV components.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ...core.vehicle import Vehicle
from ...simulation.integrators import RK45Integrator

from .auv_actuators import AUVActuators
from .auv_config import AUVConfig
from .auv_dynamics import AUVDynamics
from .auv_kinematics import AUVKinematics

# 配置模块级日志器
logger = logging.getLogger(__name__)


class AUV(Vehicle):
    """
    Complete AUV implementation.
    
    Integrates kinematics, dynamics, and actuator systems to provide
    a full 6-DOF underwater vehicle simulation.
    
    State vector (12D):
        [x, y, z, roll, pitch, yaw, u, v, w, p, q, r]
        - Position (NED): [x, y, z]
        - Attitude (Euler): [roll, pitch, yaw]
        - Linear velocity (body): [u, v, w]
        - Angular velocity (body): [p, q, r]
    """
    
    def __init__(
        self,
        config: Optional[AUVConfig] = None,
        initial_state: Optional[np.ndarray] = None
    ):
        """
        Initialize AUV.
        
        Args:
            config: AUV configuration (uses default if None)
            initial_state: Initial state vector (uses default if None)
        """
        # Use default config if not provided
        if config is None:
            config = AUVConfig()
        
        # Convert dict to AUVConfig if necessary
        if isinstance(config, dict):
            config = AUVConfig.from_dict(config)
        
        self.auv_config = config
        
        # Initialize parent
        super().__init__(config.to_dict(), initial_state)
        
        # Create subsystems
        self.kinematics = AUVKinematics()
        self.dynamics = AUVDynamics(config)
        self.actuators = AUVActuators(config)

        # Create integrator
        self.integrator = RK45Integrator()

        # Low-pass filter coefficient for control surfaces
        self.alpha = config.step_size / (config.step_size + 0.2)

        # Safety radius for collision detection
        self.safety_radius = config.safety_radius

        # Episode time tracking for energy statistics
        self._episode_time = 0.0
        self._step_count = 0
        
    def get_default_state(self) -> np.ndarray:
        """Get default initial state."""
        cfg = self.auv_config
        return np.hstack([
            cfg.initial_position,
            cfg.initial_attitude,
            cfg.initial_velocity,
            cfg.initial_angular_velocity,
        ])
    
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset AUV to initial state.
        
        Args:
            state: Initial state (if None, use default)
            
        Returns:
            Reset state vector
        """
        if state is None:
            self._state = self.get_default_state()
        else:
            self._state = state.copy()
        
        # Reset subsystems
        self.actuators.reset()
        
        # Reset time tracking
        self._episode_time = 0.0
        self._step_count = 0
        
        return self._state
    
    def step(
        self,
        action: np.ndarray,
        dt: float,
        current_velocity: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Update AUV state for one timestep.

        The ocean current affects the AUV through relative velocity:
        - Hydrodynamic forces (drag, lift) depend on velocity relative to water
        - v_relative = v_auv_body - v_current_body

        Args:
            action: Control input [thrust_cmd, rudder_cmd, elevator_cmd]
            dt: Timestep duration
            current_velocity: Ocean current velocity in body frame [u_c, v_c, w_c, 0, 0, 0] (m/s)
                             If None, assumes still water (no current)

        Returns:
            Updated state vector
        """
        # Set actuator commands (with low-pass filtering)
        prev_controls = [
            self.actuators.thrust,
            self.actuators.rudder,
            self.actuators.elevator
        ]

        thrust, rudder, elevator = self.actuators.set_controls(action)

        # Apply low-pass filter to control surfaces
        if prev_controls[1] != 0 or prev_controls[2] != 0:
            rudder = self.alpha * rudder + (1 - self.alpha) * prev_controls[1]
            elevator = self.alpha * elevator + (1 - self.alpha) * prev_controls[2]
            self.actuators.rudder = rudder
            self.actuators.elevator = elevator

        # Get AUV velocity in body frame
        velocity_body = self._state[6:9]
        angular_velocity = self._state[9:12]

        # Compute relative velocity (AUV velocity relative to water)
        # This is what determines hydrodynamic forces
        if current_velocity is not None:
            # current_velocity is [u_c, v_c, w_c, 0, 0, 0] in body frame
            current_vel_linear = current_velocity[:3]
            relative_velocity = velocity_body - current_vel_linear
        else:
            relative_velocity = velocity_body

        # Compute actuator forces using relative velocity
        # (lift/drag from control surfaces depend on relative flow)
        actuator_forces = self.actuators.compute_forces_moments(relative_velocity, angular_velocity)

        # Define state derivative function that uses relative velocity for hydrodynamics
        def state_dot_func(state, forces):
            return self.dynamics.state_derivative_with_current(
                state, forces, current_velocity
            )

        # Integrate dynamics
        new_state = self.integrator.step(
            state_dot_func,
            self._state,
            dt,
            actuator_forces
        )

        # Numerical stability check: detect NaN/Inf
        if not np.isfinite(new_state).all():
            # If state becomes invalid, keep previous state and zero velocities
            logger.warning(
                "Invalid state detected in AUV dynamics (NaN/Inf), "
                "resetting velocities to zero. State: %s", self._state
            )
            new_state = self._state.copy()
            new_state[6:12] = 0.0  # Zero out velocities

        # Clip position to reasonable bounds (e.g., within 10km cube)
        new_state[0:3] = np.clip(new_state[0:3], -10000, 10000)

        # Clip velocities to reasonable bounds
        # Linear: [-10, 10] m/s, Angular: [-2, 2] rad/s
        new_state[6:9] = np.clip(new_state[6:9], -10, 10)
        new_state[9:12] = np.clip(new_state[9:12], -2, 2)

        self._state = new_state

        # Wrap angles to [-pi, pi]
        self._state[3] = AUVKinematics.smallest_signed_angle(self._state[3])  # roll
        self._state[4] = AUVKinematics.smallest_signed_angle(self._state[4])  # pitch
        self._state[5] = AUVKinematics.smallest_signed_angle(self._state[5])  # yaw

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
        """Get velocity in world frame."""
        body_vel = self._state[6:9]
        roll, pitch, yaw = self.attitude
        return self.kinematics.body_to_world_velocity(body_vel, roll, pitch, yaw)
    
    @property
    def attitude(self) -> np.ndarray:
        """Get attitude [roll, pitch, yaw] in radians."""
        return self._state[3:6]
    
    @property
    def angular_velocity(self) -> np.ndarray:
        """Get angular velocity [p, q, r] in body frame."""
        return self._state[9:12]
    
    @property
    def relative_velocity(self) -> np.ndarray:
        """Get velocity in body frame [u, v, w]."""
        return self._state[6:9]
    
    @property
    def chi(self) -> float:
        """Get course angle (heading)."""
        world_vel = self.velocity
        return self.kinematics.compute_course_angle(world_vel)
    
    @property
    def upsilon(self) -> float:
        """Get path angle (flight path angle)."""
        world_vel = self.velocity
        return self.kinematics.compute_path_angle(world_vel)
    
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
        return self.kinematics.euler_to_rotation_matrix(roll, pitch, yaw)
    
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


"""
PID Controller for PathFollowing task.

Uses LOS (Line-of-Sight) guidance combined with PID control for:
- Heading control (yaw)
- Pitch control (depth)
- Speed control (surge)

This is a classic control approach for AUV path following.
"""

import numpy as np
from typing import Dict, Any, Optional


class PID:
    """Simple PID controller with anti-windup."""

    def __init__(self, Kp: float, Ki: float, Kd: float, dt: float = 0.1):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt

        self.integral = 0.0
        self.prev_error = 0.0
        self._output = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self._output = 0.0

    def compute(self, error: float, output_limit: float = 1.0) -> float:
        """Compute PID output with anti-windup."""
        # Anti-windup: only accumulate if output not saturated
        if abs(self._output) < output_limit:
            self.integral += error * self.dt

        # Derivative
        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error

        # PID output
        self._output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative

        return np.clip(self._output, -output_limit, output_limit)


class PIDController:
    """
    LOS + PID controller for PathFollowing task.

    The controller uses the PathFollower's LOS guidance to compute
    heading/pitch errors, then applies PID control to generate actions.

    Action space: [thrust, rudder, elevator]
        - thrust: [0, 1] forward thrust
        - rudder: [-1, 1] yaw control
        - elevator: [-1, 1] pitch control
    """

    def __init__(
        self,
        # Speed PID gains
        Kp_speed: float = 0.8,
        Ki_speed: float = 0.05,
        Kd_speed: float = 0.02,
        # Heading PID gains (more conservative to avoid oscillation)
        Kp_heading: float = 0.5,
        Ki_heading: float = 0.01,
        Kd_heading: float = 0.1,
        # Pitch PID gains (more conservative)
        Kp_pitch: float = 0.5,
        Ki_pitch: float = 0.01,
        Kd_pitch: float = 0.1,
        # Time step
        dt: float = 0.1,
    ):
        """
        Initialize PID controller.

        Args:
            Kp_speed, Ki_speed, Kd_speed: Speed control PID gains
            Kp_heading, Ki_heading, Kd_heading: Heading control PID gains
            Kp_pitch, Ki_pitch, Kd_pitch: Pitch control PID gains
            dt: Control time step
        """
        self.dt = dt

        # Create PID controllers for each channel
        self.speed_pid = PID(Kp_speed, Ki_speed, Kd_speed, dt)
        self.heading_pid = PID(Kp_heading, Ki_heading, Kd_heading, dt)
        self.pitch_pid = PID(Kp_pitch, Ki_pitch, Kd_pitch, dt)

        # Base thrust (cruise)
        self.base_thrust = 0.5

    def reset(self):
        """Reset controller state."""
        self.speed_pid.reset()
        self.heading_pid.reset()
        self.pitch_pid.reset()

    def compute_action(self, env) -> np.ndarray:
        """
        Compute control action based on current environment state.

        Args:
            env: AUVEnv instance with path_follower

        Returns:
            action: [thrust, rudder, elevator] in valid ranges
        """
        pf = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)
        if pf is None:
            raise AttributeError("env has neither 'tracker' nor 'path_follower'")

        # Speed error: positive means we're too slow
        speed_error = pf.speed_error  # Already normalized

        # Heading error: positive means we need to turn right
        heading_error = pf.heading_error  # In radians

        # Pitch error: positive means we need to pitch up
        pitch_error = pf.pitch_error  # In radians

        # Compute PID outputs
        # Speed -> thrust adjustment
        thrust_adj = self.speed_pid.compute(speed_error, output_limit=0.5)
        thrust = np.clip(self.base_thrust + thrust_adj, 0.0, 1.0)

        # Heading -> rudder
        # NTNU convention: positive rudder → yaw decreases (turn left)
        # pitch_error = actual - desired; positive error → need to turn left → positive rudder
        rudder = self.heading_pid.compute(heading_error, output_limit=1.0)

        # Pitch -> elevator
        # NTNU convention: positive elevator → pitch decreases (nose down)
        # pitch_error = actual - desired; positive error → need to pitch down → positive elevator
        elevator = self.pitch_pid.compute(pitch_error, output_limit=1.0)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action for consistency with RL interface."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'Kp_speed': 0.8,
            'Ki_speed': 0.05,
            'Kd_speed': 0.02,
            'Kp_heading': 0.5,
            'Ki_heading': 0.01,
            'Kd_heading': 0.1,
            'Kp_pitch': 0.5,
            'Ki_pitch': 0.01,
            'Kd_pitch': 0.1,
            'dt': 0.1,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'PIDController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)

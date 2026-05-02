"""
PID Controller for PathFollowing task.

Uses LOS (Line-of-Sight) guidance combined with PID control for:
- Heading control (yaw)
- Pitch control (depth)
- Speed control (surge)

This is a classic control approach for AUV path following.
"""

import numpy as np
from typing import Any, Dict, Optional, Tuple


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
        Kp_speed: float = 0.4,
        Ki_speed: float = 0.0,
        Kd_speed: float = 0.0,
        # Heading PID gains (conservative to avoid attitude termination)
        Kp_heading: float = 0.35,
        Ki_heading: float = 0.0,
        Kd_heading: float = 0.02,
        # Pitch PID gains (conservative)
        Kp_pitch: float = 0.35,
        Ki_pitch: float = 0.0,
        Kd_pitch: float = 0.02,
        max_rudder: float = 0.6,
        max_elevator: float = 0.6,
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
        self.max_rudder = max_rudder
        self.max_elevator = max_elevator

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
        tracker = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)
        if tracker is not None:
            speed_error = np.clip(getattr(tracker, 'speed_error', 0.0) / 2.0, -1.0, 1.0)
            heading_error = float(getattr(tracker, 'heading_error', 0.0))
            pitch_error = float(getattr(tracker, 'pitch_error', 0.0))
        else:
            speed_error, heading_error, pitch_error = self._fallback_point_errors(env)

        # Compute PID outputs
        # Speed -> thrust adjustment
        thrust_adj = self.speed_pid.compute(speed_error, output_limit=0.5)
        thrust = np.clip(self.base_thrust + thrust_adj, 0.0, 1.0)

        # Heading -> rudder
        rudder = self.heading_pid.compute(heading_error, output_limit=self.max_rudder)

        # Pitch -> elevator
        elevator = self.pitch_pid.compute(pitch_error, output_limit=self.max_elevator)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def _fallback_point_errors(self, env) -> Tuple[float, float, float]:
        """Fallback for legacy envs that expose a single target position."""
        target = getattr(env, '_target_position', None)
        if target is None:
            return 0.0, 0.0, 0.0

        pos = env.vehicle.position
        heading = env.vehicle.heading
        pitch = getattr(env.vehicle, 'pitch', 0.0)
        velocity = env.vehicle.velocity

        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        dz = target[2] - pos[2]
        dist_xy = np.sqrt(dx**2 + dy**2) + 1e-8

        target_heading = np.arctan2(dy, dx)
        heading_error = heading - target_heading
        heading_error = ((heading_error + np.pi) % (2 * np.pi)) - np.pi

        target_pitch = -np.arctan2(dz, dist_xy)
        pitch_error = pitch - target_pitch
        pitch_error = ((pitch_error + np.pi) % (2 * np.pi)) - np.pi

        target_speed = getattr(env, '_target_speed', 1.5)
        current_speed = np.linalg.norm(velocity)
        speed_error = np.clip((target_speed - current_speed) / 2.0, -1.0, 1.0)
        return float(speed_error), float(heading_error), float(pitch_error)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action for consistency with RL interface."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'Kp_speed': 0.4,
            'Ki_speed': 0.0,
            'Kd_speed': 0.0,
            'Kp_heading': 0.35,
            'Ki_heading': 0.0,
            'Kd_heading': 0.02,
            'Kp_pitch': 0.35,
            'Ki_pitch': 0.0,
            'Kd_pitch': 0.02,
            'max_rudder': 0.6,
            'max_elevator': 0.6,
            'dt': 0.1,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'PIDController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)

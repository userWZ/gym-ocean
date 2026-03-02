"""
PID Controller for Hover (Station-Keeping) task.

Uses position and attitude PID control to maintain the AUV
at a fixed target position.

Control strategy:
1. Position error -> desired velocity
2. Velocity error -> thrust/attitude control
3. Attitude error -> rudder/elevator control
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
        if abs(self._output) < output_limit:
            self.integral += error * self.dt

        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error

        self._output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative

        return np.clip(self._output, -output_limit, output_limit)


class PIDController:
    """
    Position + Attitude PID controller for Hover task.

    The controller computes:
    1. Position error in world frame
    2. Desired heading to point toward target (if far)
    3. Thrust to move toward target
    4. Attitude control for stability

    Action space: [thrust, rudder, elevator]
        - thrust: [0, 1] forward thrust
        - rudder: [-1, 1] yaw control
        - elevator: [-1, 1] pitch control
    """

    def __init__(
        self,
        # Position control gains
        Kp_position: float = 0.3,
        Ki_position: float = 0.01,
        Kd_position: float = 0.1,
        # Heading control gains
        Kp_heading: float = 1.0,
        Ki_heading: float = 0.02,
        Kd_heading: float = 0.15,
        # Depth control gains
        Kp_depth: float = 0.5,
        Ki_depth: float = 0.02,
        Kd_depth: float = 0.1,
        # Time step
        dt: float = 0.1,
        # Position tolerance for "arrived"
        position_tolerance: float = 1.0,
    ):
        """
        Initialize PID controller for hover.

        Args:
            Kp_position, Ki_position, Kd_position: Horizontal position control
            Kp_heading, Ki_heading, Kd_heading: Heading alignment control
            Kp_depth, Ki_depth, Kd_depth: Depth control
            dt: Control time step
            position_tolerance: Distance within which to reduce thrust
        """
        self.dt = dt
        self.position_tolerance = position_tolerance

        # Horizontal distance control -> thrust
        self.position_pid = PID(Kp_position, Ki_position, Kd_position, dt)
        # Heading alignment -> rudder
        self.heading_pid = PID(Kp_heading, Ki_heading, Kd_heading, dt)
        # Depth control -> elevator
        self.depth_pid = PID(Kp_depth, Ki_depth, Kd_depth, dt)

        self.target_position: Optional[np.ndarray] = None

    def reset(self):
        """Reset controller state."""
        self.position_pid.reset()
        self.heading_pid.reset()
        self.depth_pid.reset()
        self.target_position = None

    def set_target(self, target_position: np.ndarray):
        """Set target hover position."""
        self.target_position = np.array(target_position)

    def compute_action(self, env) -> np.ndarray:
        """
        Compute control action based on current environment state.

        Args:
            env: AUVEnv instance

        Returns:
            action: [thrust, rudder, elevator] in valid ranges
        """
        # Get target from task info if not set
        if self.target_position is None:
            task = env.primary_task
            if hasattr(task, 'target_position') and task.target_position is not None:
                self.target_position = task.target_position.copy()
            else:
                # Default to origin
                self.target_position = np.array([0.0, 0.0, 0.0])

        # Get vehicle state
        position = env.vehicle.position
        attitude = env.vehicle.attitude
        yaw = attitude[2]

        # Compute position error in world frame
        error_world = self.target_position - position

        # Horizontal error
        error_xy = error_world[:2]
        horizontal_distance = np.linalg.norm(error_xy)

        # Depth error (positive = need to go down, negative = need to go up)
        depth_error = error_world[2]

        # Compute desired heading to target
        if horizontal_distance > 0.1:
            desired_heading = np.arctan2(error_xy[1], error_xy[0])
        else:
            desired_heading = yaw  # Maintain current heading when close

        # Heading error (wrap to [-pi, pi])
        heading_error = desired_heading - yaw
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        # --- Compute control outputs ---

        # Thrust: based on horizontal distance
        # Reduce thrust when close to target or when not facing target
        heading_alignment = np.cos(heading_error)  # 1 when aligned, -1 when opposite

        if horizontal_distance > self.position_tolerance:
            # Move toward target
            thrust_base = self.position_pid.compute(horizontal_distance, output_limit=1.0)
            # Scale by heading alignment (don't thrust if facing wrong way)
            thrust = np.clip(thrust_base * max(heading_alignment, 0.0), 0.0, 1.0)
        else:
            # Near target, minimal thrust to maintain position
            thrust = 0.1

        # Rudder: align heading with target direction
        rudder = -self.heading_pid.compute(heading_error, output_limit=1.0)

        # Elevator: control depth
        # NTNU convention: positive elevator → pitch down (nose down)
        # depth_error = target_z - vehicle_z; positive → target deeper → need to pitch down → positive elevator
        elevator = self.depth_pid.compute(depth_error, output_limit=1.0)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action for consistency with RL interface."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'Kp_position': 0.3,
            'Ki_position': 0.01,
            'Kd_position': 0.1,
            'Kp_heading': 1.0,
            'Ki_heading': 0.02,
            'Kd_heading': 0.15,
            'Kp_depth': 0.5,
            'Ki_depth': 0.02,
            'Kd_depth': 0.1,
            'dt': 0.1,
            'position_tolerance': 1.0,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'PIDController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)

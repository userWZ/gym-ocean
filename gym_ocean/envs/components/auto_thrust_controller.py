"""
Auto thrust controller component.

Provides automatic thrust control using a PI controller,
matching gym_auv's approach where thrust is controlled automatically
while the agent only learns rudder and elevator control.

This allows using a 2D action space [rudder, elevator] instead of
3D [thrust, rudder, elevator], which significantly simplifies learning.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from ...utils.controllers import PI


class AutoThrustController:
    """
    Automatic thrust controller using PI control.

    This controller maintains cruise speed automatically using a PI controller,
    matching the approach used in gym_auv. The agent only needs to learn
    rudder and elevator control, reducing the action space from 3D to 2D.

    Usage:
        controller = AutoThrustController(cruise_speed=1.5)

        # In environment step:
        thrust = controller.compute_thrust(vehicle)
        full_action = controller.augment_action(action_2d, vehicle)

    Configuration:
        cruise_speed: Target speed to maintain (default: 1.5 m/s)
        Kp: Proportional gain (default: 2.0)
        Ki: Integral gain (default: 1.5)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the auto thrust controller.

        Args:
            config: Configuration dictionary with optional keys:
                - cruise_speed: Target cruise speed (m/s)
                - Kp: Proportional gain for PI controller
                - Ki: Integral gain for PI controller
                - step_size: Time step for controller integration
        """
        config = config or {}

        self.cruise_speed = config.get('cruise_speed', 1.5)
        self.Kp = config.get('Kp', 2.0)
        self.Ki = config.get('Ki', 1.5)
        self.step_size = config.get('step_size', 0.1)

        # Initialize PI controller
        self._pi_controller = PI(Kp=self.Kp, Ki=self.Ki)

        # For tracking
        self._last_thrust = 0.0
        self._last_u_error = 0.0

    def reset(self) -> None:
        """Reset the controller state."""
        self._pi_controller = PI(Kp=self.Kp, Ki=self.Ki)
        self._last_thrust = 0.0
        self._last_u_error = 0.0

    def compute_thrust(self, vehicle: Any) -> float:
        """
        Compute thrust command to maintain cruise speed.

        Args:
            vehicle: Vehicle object with relative_velocity attribute

        Returns:
            Thrust command in range [0, 1]
        """
        # Get current forward velocity (surge velocity in body frame)
        if hasattr(vehicle, 'relative_velocity'):
            current_speed = vehicle.relative_velocity[0]
        elif hasattr(vehicle, 'velocity'):
            current_speed = vehicle.velocity[0]
        else:
            current_speed = 0.0

        # Compute speed error (normalized to [-1, 1] as in gym_auv)
        u_error = np.clip((self.cruise_speed - current_speed) / 2.0, -1.0, 1.0)
        self._last_u_error = u_error

        # Compute thrust using PI controller
        thrust = self._pi_controller.u(u_error)

        # Clip thrust to valid range
        thrust = np.clip(thrust, 0.0, 1.0)
        self._last_thrust = thrust

        return thrust

    def augment_action(
        self,
        action: np.ndarray,
        vehicle: Any
    ) -> np.ndarray:
        """
        Augment 2D action with computed thrust.

        Args:
            action: 2D action array [rudder, elevator]
            vehicle: Vehicle object for speed computation

        Returns:
            3D action array [thrust, rudder, elevator]
        """
        action = np.asarray(action)

        # Ensure action is 2D
        if len(action) != 2:
            raise ValueError(f"Expected 2D action [rudder, elevator], got {len(action)}D")

        # Compute thrust
        thrust = self.compute_thrust(vehicle)

        # Create full action
        full_action = np.array([thrust, action[0], action[1]], dtype=np.float32)

        return full_action

    def get_info(self) -> Dict[str, float]:
        """Get controller state information."""
        return {
            'thrust': float(self._last_thrust),
            'u_error': float(self._last_u_error),
            'cruise_speed': self.cruise_speed,
        }

    @property
    def action_space_size(self) -> int:
        """Return the action space size for external use (2D)."""
        return 2


class ThrustControlMode:
    """Enum-like class for thrust control modes."""
    MANUAL = 'manual'  # PPO controls thrust (3D action space)
    AUTO = 'auto'      # PI controller controls thrust (2D action space)

    @classmethod
    def is_valid(cls, mode: str) -> bool:
        return mode in (cls.MANUAL, cls.AUTO)

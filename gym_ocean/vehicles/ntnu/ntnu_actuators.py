"""
NTNU AUV Actuators.

Implements the actuator model from gym_auv:
- Direct thrust force (0 to thrust_max N)
- Rudder angle with low-pass filter
- Elevator angle with low-pass filter

The low-pass filter simulates the actuator response time.

Reference: gym_auv/objects/auv3d.py
"""

import numpy as np
from typing import Tuple

from .ntnu_config import NTNUConfig


class NTNUActuators:
    """
    Actuator model for NTNU AUV.

    Converts normalized actions [-1, 1] to physical actuator commands
    with low-pass filtering for rudder and elevator.

    Input actions (normalized):
        - action[0]: thrust (0 to 1) -> (0 to thrust_max N)
        - action[1]: rudder (-1 to 1) -> (-rudder_max to rudder_max rad)
        - action[2]: elevator (-1 to 1) -> (-elevator_max to elevator_max rad)

    Output commands:
        - thrust: Force in Newtons
        - rudder_angle: Angle in radians
        - elevator_angle: Angle in radians
    """

    def __init__(self, config: NTNUConfig):
        """
        Initialize actuators.

        Args:
            config: NTNU configuration
        """
        self.config = config

        # Current actuator states
        self._thrust = 0.0
        self._rudder_angle = 0.0
        self._elevator_angle = 0.0

        # Low-pass filter coefficient
        # alpha = dt / (tau + dt)
        self._alpha = config.step_size / (config.lowpass_tau + config.step_size)

    def reset(self) -> None:
        """Reset actuator states to zero."""
        self._thrust = 0.0
        self._rudder_angle = 0.0
        self._elevator_angle = 0.0

    def compute_commands(
        self,
        action: np.ndarray,
        dt: float = None
    ) -> np.ndarray:
        """
        Compute actuator commands from normalized action.

        Args:
            action: Normalized action [thrust, rudder, elevator]
                    thrust: [0, 1], rudder: [-1, 1], elevator: [-1, 1]
            dt: Time step (optional, uses config.step_size if not provided)

        Returns:
            Physical commands [thrust_N, rudder_rad, elevator_rad]
        """
        cfg = self.config

        # Update filter coefficient if dt changed
        if dt is not None and dt != cfg.step_size:
            alpha = dt / (cfg.lowpass_tau + dt)
        else:
            alpha = self._alpha

        # Un-normalize actions
        # Thrust: [0, 1] -> [0, thrust_max]
        commanded_thrust = np.clip(action[0], 0, 1) * cfg.thrust_max

        # Rudder: [-1, 1] -> [-rudder_max, rudder_max]
        commanded_rudder = np.clip(action[1], -1, 1) * cfg.rudder_max

        # Elevator: [-1, 1] -> [-elevator_max, elevator_max]
        commanded_elevator = np.clip(action[2], -1, 1) * cfg.elevator_max

        # Apply low-pass filter to rudder and elevator (not thrust)
        # y[k] = alpha * u[k] + (1 - alpha) * y[k-1]
        self._thrust = commanded_thrust  # No filter on thrust
        self._rudder_angle = alpha * commanded_rudder + (1 - alpha) * self._rudder_angle
        self._elevator_angle = alpha * commanded_elevator + (1 - alpha) * self._elevator_angle

        return np.array([self._thrust, self._rudder_angle, self._elevator_angle])

    def get_state(self) -> dict:
        """Get current actuator state."""
        return {
            'thrust': self._thrust,
            'rudder_angle': self._rudder_angle,
            'elevator_angle': self._elevator_angle,
        }

    @property
    def thrust(self) -> float:
        """Current thrust (N)."""
        return self._thrust

    @property
    def rudder_angle(self) -> float:
        """Current rudder angle (rad)."""
        return self._rudder_angle

    @property
    def elevator_angle(self) -> float:
        """Current elevator angle (rad)."""
        return self._elevator_angle

    @property
    def commands(self) -> np.ndarray:
        """Current actuator commands [thrust, rudder, elevator]."""
        return np.array([self._thrust, self._rudder_angle, self._elevator_angle])


class NTNUEnergyModel:
    """
    Energy consumption model for NTNU AUV.

    Computes power consumption based on:
    - Thrust power (propulsion)
    - Control power (rudder/elevator actuation)
    - Base power (sensors, computers, etc.)

    Reference: gym_auv/objects/auv3d.py calculate_energy_consumption()
    
    Energy calculation (verified from gym_auv source code):
        thrust_power = |thrust| × speed × 0.8, clipped to [0, 50W]
        rudder_power = |rudder_angle| × 0.6
        elevator_power = |elevator_angle| × 0.6
        control_power = rudder + elevator, clipped to [0, 10W]
        total_power = thrust_power + control_power + 5.0W
    """

    def __init__(self, config: NTNUConfig = None):
        """
        Initialize energy model.

        Args:
            config: NTNU configuration (optional)
        """
        # Energy consumption coefficients (from gym_auv/objects/auv3d.py)
        self.thrust_power_coeff = 0.8     # Thrust efficiency
        self.rudder_power_coeff = 0.6     # Rudder power coefficient
        self.elevator_power_coeff = 0.6   # Elevator power coefficient
        self.base_power = 5.0             # Base system power (W)
        self.max_thrust_power = 50.0      # Maximum thrust power (W)
        self.max_control_power = 10.0     # Maximum control power (W)

        # Tracking
        self.total_energy = 0.0
        self.power_history = []
        self.energy_history = []

    def reset(self) -> None:
        """Reset energy tracking."""
        self.total_energy = 0.0
        self.power_history = []
        self.energy_history = []

    def compute_power(
        self,
        thrust: float,
        rudder_angle: float,
        elevator_angle: float,
        speed: float,
        dt: float
    ) -> float:
        """
        Compute power consumption for current timestep.

        Args:
            thrust: Thrust force (N)
            rudder_angle: Rudder angle (rad)
            elevator_angle: Elevator angle (rad)
            speed: Vehicle speed (m/s)
            dt: Time step (s)

        Returns:
            Power consumption (W)
        """
        # Thrust power (based on thrust and speed)
        thrust_power = abs(thrust) * abs(speed) * self.thrust_power_coeff
        thrust_power = np.clip(thrust_power, 0, self.max_thrust_power)

        # Control power (based on control surface angles)
        rudder_power = abs(rudder_angle) * self.rudder_power_coeff
        elevator_power = abs(elevator_angle) * self.elevator_power_coeff
        control_power = np.clip(rudder_power + elevator_power, 0, self.max_control_power)

        # Total power
        total_power = thrust_power + control_power + self.base_power

        # Update energy tracking
        energy_step = total_power * dt
        self.total_energy += energy_step
        self.power_history.append(total_power)
        self.energy_history.append(self.total_energy)

        return total_power

    def get_stats(self) -> dict:
        """Get energy consumption statistics."""
        if len(self.power_history) == 0:
            return {
                'total_energy': 0.0,
                'average_power': 0.0,
                'max_power': 0.0,
            }

        return {
            'total_energy': self.total_energy,
            'average_power': np.mean(self.power_history),
            'max_power': np.max(self.power_history),
        }

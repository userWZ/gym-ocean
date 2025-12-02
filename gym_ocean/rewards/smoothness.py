"""
Control smoothness reward component.

Penalizes jerky or oscillating control inputs.
"""

from typing import Any, Dict, Optional
import numpy as np

from ..core.reward_component import RewardComponent


class SmoothnessReward(RewardComponent):
    """
    Reward for smooth control actions.

    Penalizes:
    - Large control inputs
    - Rapid changes in control (jerk)
    - Oscillating behavior
    """

    name = 'smoothness'
    default_weight = 0.1
    description = "Penalizes jerky control"

    def _setup(self) -> None:
        # Penalty weights
        self.action_magnitude_weight = self.config.get('action_magnitude_weight', 0.3)
        self.action_change_weight = self.config.get('action_change_weight', 0.7)

        # Previous action for computing change
        self.previous_action: Optional[np.ndarray] = None

        # Action limits for normalization
        self.action_scale = self.config.get('action_scale', 1.0)

    def reset(self) -> None:
        self.previous_action = None

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute smoothness reward.

        Penalizes:
        1. Large action magnitudes
        2. Large action changes (delta from previous step)
        """
        reward = 0.0
        action = np.asarray(action)

        # Action magnitude penalty
        action_norm = np.linalg.norm(action) / (len(action) * self.action_scale)
        reward -= self.action_magnitude_weight * (action_norm ** 2)

        # Action change penalty
        if self.previous_action is not None:
            action_change = np.linalg.norm(action - self.previous_action)
            normalized_change = action_change / (2 * self.action_scale * len(action))
            reward -= self.action_change_weight * (normalized_change ** 2)

        self.previous_action = action.copy()

        return reward

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'previous_action': self.previous_action.tolist() if self.previous_action is not None else None,
        }


class ActionPenaltyReward(RewardComponent):
    """
    Simple action regularization reward.

    Penalizes large control inputs to encourage minimal effort control.
    """

    name = 'action_penalty'
    default_weight = 0.05
    description = "Penalizes control effort"

    def _setup(self) -> None:
        # Which action indices to penalize (default: all)
        self.action_indices = self.config.get('action_indices', None)

        # Penalty type: 'l1', 'l2', 'l2_squared'
        self.penalty_type = self.config.get('penalty_type', 'l2_squared')

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """Compute action penalty."""
        action = np.asarray(action)

        if self.action_indices is not None:
            action = action[self.action_indices]

        if self.penalty_type == 'l1':
            penalty = np.sum(np.abs(action))
        elif self.penalty_type == 'l2':
            penalty = np.linalg.norm(action)
        else:  # l2_squared
            penalty = np.sum(action ** 2)

        return -penalty


class AngularVelocityReward(RewardComponent):
    """
    Reward for stable angular velocity.

    Penalizes high angular velocities to encourage smooth rotation.
    """

    name = 'angular_velocity'
    default_weight = 0.2
    description = "Penalizes high angular velocities"

    def _setup(self) -> None:
        self.max_angular_velocity = self.config.get('max_angular_velocity', 1.0)  # rad/s

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Expected next_state keys:
            - angular_velocity: np.ndarray [p, q, r] (rad/s)
            or
            - velocity: np.ndarray [u, v, w, p, q, r]
        """
        if 'angular_velocity' in next_state:
            angular_vel = np.asarray(next_state['angular_velocity'])
        elif 'velocity' in next_state and len(next_state['velocity']) >= 6:
            angular_vel = np.asarray(next_state['velocity'][3:6])
        else:
            return 0.0

        # Compute penalty
        angular_magnitude = np.linalg.norm(angular_vel)
        normalized = min(angular_magnitude / self.max_angular_velocity, 1.0)

        return -(normalized ** 2)

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        if 'angular_velocity' in next_state:
            angular_vel = next_state['angular_velocity']
        elif 'velocity' in next_state and len(next_state['velocity']) >= 6:
            angular_vel = next_state['velocity'][3:6]
        else:
            angular_vel = [0, 0, 0]

        return {
            'angular_velocity_magnitude': float(np.linalg.norm(angular_vel)),
        }


class RollStabilityReward(RewardComponent):
    """
    Roll stability penalty component (gym_auv compatible).

    Penalizes large roll angles and roll rates to encourage stable flight.
    This is important for underwater vehicles where roll instability
    can lead to control difficulties and inefficient propulsion.

    Reference: gym_auv step_reward() uses:
        reward_roll = roll² * reward_roll + roll_rate² * reward_rollrate
    """

    name = 'roll_stability'
    default_weight = 1.0
    description = "Penalizes roll angle and rate for stability"

    def _setup(self) -> None:
        # Roll angle penalty weight (negative = penalty)
        # gym_auv default: reward_roll = -1
        self.roll_weight = self.config.get('roll_weight', -1.0)

        # Roll rate penalty weight (negative = penalty)
        # gym_auv default: reward_rollrate = -1
        self.rollrate_weight = self.config.get('rollrate_weight', -1.0)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute roll stability penalty.

        Expected next_state keys:
            - roll: float (radians)
            - roll_rate: float (rad/s)
            or
            - attitude: np.ndarray [roll, pitch, yaw]
            - angular_velocity or velocity: np.ndarray with p (roll rate) at index 0 or 3
        """
        # Get roll angle
        if 'roll' in next_state:
            roll = next_state['roll']
        elif 'attitude' in next_state:
            roll = next_state['attitude'][0]
        else:
            roll = 0.0

        # Get roll rate
        if 'roll_rate' in next_state:
            roll_rate = next_state['roll_rate']
        elif 'angular_velocity' in next_state:
            roll_rate = next_state['angular_velocity'][0]
        elif 'velocity' in next_state and len(next_state['velocity']) >= 4:
            roll_rate = next_state['velocity'][3]  # p component
        else:
            roll_rate = 0.0

        # gym_auv style: roll² * weight + roll_rate² * weight
        return roll ** 2 * self.roll_weight + roll_rate ** 2 * self.rollrate_weight

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        # Get roll angle
        if 'roll' in next_state:
            roll = next_state['roll']
        elif 'attitude' in next_state:
            roll = next_state['attitude'][0]
        else:
            roll = 0.0

        # Get roll rate
        if 'roll_rate' in next_state:
            roll_rate = next_state['roll_rate']
        elif 'angular_velocity' in next_state:
            roll_rate = next_state['angular_velocity'][0]
        elif 'velocity' in next_state and len(next_state['velocity']) >= 4:
            roll_rate = next_state['velocity'][3]
        else:
            roll_rate = 0.0

        return {
            'roll': float(roll),
            'roll_rate': float(roll_rate),
        }


class RudderUsageReward(RewardComponent):
    """
    Rudder usage penalty component (gym_auv compatible).

    Penalizes rudder (steering) control usage.
    Supports both 2D [rudder, elevator] and 3D [thrust, rudder, elevator] actions.

    Reference: gym_auv step_reward() uses:
        reward_rudder = rudder² * reward_use_rudder (where reward_use_rudder = -0.1)

    This component returns -rudder², so weight should be positive (e.g., 0.1)
    to get final reward of -0.1 * rudder² (matching gym_auv).
    """

    name = 'rudder_usage'
    default_weight = 0.1  # Positive weight * negative return = penalty
    description = "Penalizes rudder usage for smooth steering"

    def _setup(self) -> None:
        # Action dimension: 'auto', 2, or 3
        self.action_dim = self.config.get('action_dim', 'auto')

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute rudder usage penalty.

        Args:
            action: Either [rudder, elevator] (2D) or [thrust, rudder, elevator] (3D)
        """
        action = np.asarray(action)

        # Determine action dimension
        if self.action_dim == 'auto':
            action_dim = len(action)
        else:
            action_dim = self.action_dim

        if action_dim == 2:
            rudder = action[0]
        elif action_dim >= 3:
            rudder = action[1]
        else:
            return 0.0

        # gym_auv style: rudder² (weight applied externally via reward_weights)
        return -(rudder ** 2)

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {}


class ElevatorUsageReward(RewardComponent):
    """
    Elevator usage penalty component (gym_auv compatible).

    Penalizes elevator (pitch control) usage.
    Supports both 2D [rudder, elevator] and 3D [thrust, rudder, elevator] actions.

    Reference: gym_auv step_reward() uses:
        reward_elevator = elevator² * reward_use_elevator (where reward_use_elevator = -0.1)

    This component returns -elevator², so weight should be positive (e.g., 0.1)
    to get final reward of -0.1 * elevator² (matching gym_auv).
    """

    name = 'elevator_usage'
    default_weight = 0.1  # Positive weight * negative return = penalty
    description = "Penalizes elevator usage for smooth pitch control"

    def _setup(self) -> None:
        # Action dimension: 'auto', 2, or 3
        self.action_dim = self.config.get('action_dim', 'auto')

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute elevator usage penalty.

        Args:
            action: Either [rudder, elevator] (2D) or [thrust, rudder, elevator] (3D)
        """
        action = np.asarray(action)

        # Determine action dimension
        if self.action_dim == 'auto':
            action_dim = len(action)
        else:
            action_dim = self.action_dim

        if action_dim == 2:
            elevator = action[1]
        elif action_dim >= 3:
            elevator = action[2]
        else:
            return 0.0

        # gym_auv style: elevator² (weight applied externally via reward_weights)
        return -(elevator ** 2)

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {}


class ControlUsageReward(RewardComponent):
    """
    Combined control usage penalty (convenience wrapper).

    For separate weights, use RudderUsageReward and ElevatorUsageReward instead.
    """

    name = 'control_usage'
    default_weight = 1.0
    description = "Penalizes control usage (combined rudder + elevator)"

    def _setup(self) -> None:
        self.rudder_weight = self.config.get('rudder_weight', -0.1)
        self.elevator_weight = self.config.get('elevator_weight', -0.1)
        self.thrust_weight = self.config.get('thrust_weight', 0.0)
        self.action_dim = self.config.get('action_dim', 'auto')

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        action = np.asarray(action)
        reward = 0.0

        if self.action_dim == 'auto':
            action_dim = len(action)
        else:
            action_dim = self.action_dim

        if action_dim == 2:
            rudder, elevator = action[0], action[1]
            thrust = 0.0
        elif action_dim >= 3:
            thrust, rudder, elevator = action[0], action[1], action[2]
        else:
            return 0.0

        reward += thrust ** 2 * self.thrust_weight
        reward += rudder ** 2 * self.rudder_weight
        reward += elevator ** 2 * self.elevator_weight

        return reward

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {}

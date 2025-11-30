"""
Safety constraint reward/cost components.

Enforces operational safety limits on velocity, attitude, etc.
"""

from typing import Any, Dict, List
import numpy as np

from ..core.reward_component import RewardComponent, CostComponent


class SafetyReward(RewardComponent):
    """
    Reward for staying within safe operational limits.

    Penalizes:
    - Excessive linear velocity
    - Excessive angular velocity
    - Extreme attitudes (roll, pitch)
    - Operating outside safe depth range
    """

    name = 'safety'
    default_weight = 0.3
    description = "Penalizes unsafe states"

    def _setup(self) -> None:
        # Velocity limits
        self.max_linear_velocity = self.config.get('max_linear_velocity', 3.0)  # m/s
        self.max_angular_velocity = self.config.get('max_angular_velocity', 1.0)  # rad/s

        # Attitude limits
        self.max_roll = self.config.get('max_roll', np.deg2rad(30))  # rad
        self.max_pitch = self.config.get('max_pitch', np.deg2rad(45))  # rad

        # Depth limits
        self.min_depth = self.config.get('min_depth', -2.0)  # min depth (negative = underwater)
        self.max_depth = self.config.get('max_depth', -100.0)  # max depth

        # Component weights
        self.velocity_weight = self.config.get('velocity_weight', 0.3)
        self.attitude_weight = self.config.get('attitude_weight', 0.3)
        self.depth_weight = self.config.get('depth_weight', 0.4)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute safety reward.

        Expected next_state keys:
            - velocity: np.ndarray [u, v, w, p, q, r]
            - attitude: np.ndarray [roll, pitch, yaw]
            - position: np.ndarray [x, y, z]
        """
        reward = 0.0

        # Velocity safety
        velocity = next_state.get('velocity', np.zeros(6))
        if len(velocity) >= 3:
            linear_vel = np.linalg.norm(velocity[:3])
            if linear_vel > self.max_linear_velocity:
                excess = (linear_vel - self.max_linear_velocity) / self.max_linear_velocity
                reward -= self.velocity_weight * (excess ** 2)

        if len(velocity) >= 6:
            angular_vel = np.linalg.norm(velocity[3:6])
            if angular_vel > self.max_angular_velocity:
                excess = (angular_vel - self.max_angular_velocity) / self.max_angular_velocity
                reward -= self.velocity_weight * (excess ** 2)

        # Attitude safety
        attitude = next_state.get('attitude', np.zeros(3))
        if len(attitude) >= 2:
            roll, pitch = attitude[0], attitude[1]

            if abs(roll) > self.max_roll:
                excess = (abs(roll) - self.max_roll) / self.max_roll
                reward -= self.attitude_weight * (excess ** 2)

            if abs(pitch) > self.max_pitch:
                excess = (abs(pitch) - self.max_pitch) / self.max_pitch
                reward -= self.attitude_weight * (excess ** 2)

        # Depth safety
        position = next_state.get('position', np.zeros(3))
        if len(position) >= 3:
            depth = position[2]  # z is depth (negative is underwater)

            if depth > self.min_depth:  # Too shallow
                excess = (depth - self.min_depth) / abs(self.min_depth)
                reward -= self.depth_weight * (excess ** 2)

            if depth < self.max_depth:  # Too deep
                excess = (self.max_depth - depth) / abs(self.max_depth)
                reward -= self.depth_weight * (excess ** 2)

        return reward

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        velocity = next_state.get('velocity', np.zeros(6))
        attitude = next_state.get('attitude', np.zeros(3))
        position = next_state.get('position', np.zeros(3))

        linear_vel = np.linalg.norm(velocity[:3]) if len(velocity) >= 3 else 0.0
        angular_vel = np.linalg.norm(velocity[3:6]) if len(velocity) >= 6 else 0.0

        return {
            'linear_velocity': linear_vel,
            'angular_velocity': angular_vel,
            'roll': attitude[0] if len(attitude) > 0 else 0.0,
            'pitch': attitude[1] if len(attitude) > 1 else 0.0,
            'depth': position[2] if len(position) > 2 else 0.0,
        }


class VelocityCost(CostComponent):
    """
    Cost component for velocity constraint (Safe RL).
    """

    name = 'velocity'
    default_weight = 1.0
    description = "Velocity constraint cost"
    cost_limit = 10.0

    def _setup(self) -> None:
        self.max_linear_velocity = self.config.get('max_linear_velocity', 3.0)
        self.max_angular_velocity = self.config.get('max_angular_velocity', 1.0)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        cost = 0.0
        velocity = next_state.get('velocity', np.zeros(6))

        if len(velocity) >= 3:
            linear_vel = np.linalg.norm(velocity[:3])
            if linear_vel > self.max_linear_velocity:
                cost += (linear_vel - self.max_linear_velocity) / self.max_linear_velocity

        if len(velocity) >= 6:
            angular_vel = np.linalg.norm(velocity[3:6])
            if angular_vel > self.max_angular_velocity:
                cost += (angular_vel - self.max_angular_velocity) / self.max_angular_velocity

        return cost

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        velocity = next_state.get('velocity', np.zeros(6))
        linear_vel = np.linalg.norm(velocity[:3]) if len(velocity) >= 3 else 0.0
        angular_vel = np.linalg.norm(velocity[3:6]) if len(velocity) >= 6 else 0.0
        return linear_vel > self.max_linear_velocity or angular_vel > self.max_angular_velocity


class AttitudeCost(CostComponent):
    """
    Cost component for attitude constraint (Safe RL).
    """

    name = 'attitude'
    default_weight = 1.0
    description = "Attitude constraint cost"
    cost_limit = 10.0

    def _setup(self) -> None:
        self.max_roll = self.config.get('max_roll', np.deg2rad(30))
        self.max_pitch = self.config.get('max_pitch', np.deg2rad(45))

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        cost = 0.0
        attitude = next_state.get('attitude', np.zeros(3))

        if len(attitude) >= 2:
            roll, pitch = attitude[0], attitude[1]

            if abs(roll) > self.max_roll:
                cost += (abs(roll) - self.max_roll) / self.max_roll

            if abs(pitch) > self.max_pitch:
                cost += (abs(pitch) - self.max_pitch) / self.max_pitch

        return cost

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        attitude = next_state.get('attitude', np.zeros(3))
        if len(attitude) < 2:
            return False
        return abs(attitude[0]) > self.max_roll or abs(attitude[1]) > self.max_pitch


class DepthCost(CostComponent):
    """
    Cost component for depth constraint (Safe RL).
    """

    name = 'depth'
    default_weight = 1.0
    description = "Depth constraint cost"
    cost_limit = 5.0

    def _setup(self) -> None:
        self.min_depth = self.config.get('min_depth', -2.0)
        self.max_depth = self.config.get('max_depth', -100.0)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        position = next_state.get('position', np.zeros(3))
        if len(position) < 3:
            return 0.0

        depth = position[2]
        cost = 0.0

        if depth > self.min_depth:
            cost += (depth - self.min_depth) / abs(self.min_depth)

        if depth < self.max_depth:
            cost += (self.max_depth - depth) / abs(self.max_depth)

        return cost

    def is_violated(self, next_state: Dict[str, Any]) -> bool:
        position = next_state.get('position', np.zeros(3))
        if len(position) < 3:
            return False
        depth = position[2]
        return depth > self.min_depth or depth < self.max_depth

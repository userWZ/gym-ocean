"""
Position tracking reward component for hover task.

Rewards maintaining position at target.
"""

from typing import Any, Dict
import numpy as np

from ....envs.rewards.reward_component import RewardComponent


class PositionTrackingReward(RewardComponent):
    """
    Reward for position tracking (hover/station-keeping).

    Computes reward based on distance from target position.
    Used for hover task and trajectory tracking.
    """

    name = 'position_tracking'
    default_weight = 1.0
    description = "Rewards maintaining position at target"

    def _setup(self) -> None:
        # Maximum position error for normalization
        self.max_position_error = self.config.get('max_position_error', 20.0)

        # Target position (can be set dynamically)
        self.target_position = self.config.get('target_position', None)

        # Velocity penalty (should be low for stable hover)
        self.velocity_weight = self.config.get('velocity_weight', 0.3)
        self.max_velocity = self.config.get('max_velocity', 3.0)

    def set_target(self, position: np.ndarray) -> None:
        """Set the target position."""
        self.target_position = np.asarray(position)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute position tracking reward.

        Expected next_state keys:
            - position: np.ndarray [x, y, z]
            - velocity: np.ndarray [u, v, w, ...] (optional)
        """
        reward = 0.0

        # Position error
        position = next_state.get('position', np.zeros(3))

        # Use provided target or from state
        target = self.target_position
        if target is None:
            target = next_state.get('target_position', np.zeros(3))

        if target is not None:
            position_error = np.linalg.norm(position - target)
            normalized_error = min(position_error / self.max_position_error, 1.0)
            reward -= normalized_error ** 2

        # Velocity penalty (want low velocity for hover)
        velocity = next_state.get('velocity', np.zeros(6))
        if len(velocity) >= 3:
            velocity_magnitude = np.linalg.norm(velocity[:3])
            normalized_vel = min(velocity_magnitude / self.max_velocity, 1.0)
            reward -= self.velocity_weight * (normalized_vel ** 2)

        return reward

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        position = next_state.get('position', np.zeros(3))
        target = self.target_position
        if target is None:
            target = next_state.get('target_position', np.zeros(3))

        error = np.linalg.norm(position - target) if target is not None else 0.0

        return {
            'position_error': error,
            'target_position': target.tolist() if target is not None else None,
        }

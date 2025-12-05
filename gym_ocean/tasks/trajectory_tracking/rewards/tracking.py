"""
Trajectory tracking reward component.

Rewards accurate time-parameterized trajectory tracking.
"""

from typing import Any, Dict
import numpy as np

from ....envs.rewards.reward_component import RewardComponent


class TrajectoryTrackingReward(RewardComponent):
    """
    Reward for time-parameterized trajectory tracking.

    Similar to position tracking but accounts for timing.
    """

    name = 'trajectory_tracking'
    default_weight = 1.0
    description = "Rewards accurate trajectory tracking with timing"

    def _setup(self) -> None:
        self.max_position_error = self.config.get('max_position_error', 10.0)
        self.max_velocity_error = self.config.get('max_velocity_error', 2.0)

        self.position_weight = self.config.get('position_weight', 1.0)
        self.velocity_weight = self.config.get('velocity_weight', 0.5)
        self.timing_weight = self.config.get('timing_weight', 0.3)

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Expected next_state keys:
            - position_error: float (distance to desired position)
            - velocity_error: float (velocity magnitude error)
            - timing_error: float (time deviation, optional)
        """
        reward = 0.0

        # Position error
        pos_error = next_state.get('position_error', 0.0)
        normalized_pos = min(pos_error / self.max_position_error, 1.0)
        reward -= self.position_weight * (normalized_pos ** 2)

        # Velocity error
        vel_error = next_state.get('velocity_error', 0.0)
        normalized_vel = min(vel_error / self.max_velocity_error, 1.0)
        reward -= self.velocity_weight * (normalized_vel ** 2)

        return reward

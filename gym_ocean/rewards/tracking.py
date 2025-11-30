"""
Tracking reward component.

Rewards accurate path/trajectory following.
"""

from typing import Any, Dict, Optional
import numpy as np

from ..core.reward_component import RewardComponent


class TrackingReward(RewardComponent):
    """
    Reward for tracking accuracy (path following).

    Computes reward based on:
    - Cross-track error (lateral deviation from path)
    - Heading error (alignment with path direction)
    - Pitch error (vertical alignment)
    - Progress along path (optional)

    The reward is negative (penalty) for errors, with larger errors
    receiving larger penalties.
    """

    name = 'tracking'
    default_weight = 1.0
    description = "Rewards accurate path/trajectory tracking"

    def _setup(self) -> None:
        # Maximum cross-track error for normalization
        self.max_cross_track_error = self.config.get('max_cross_track_error', 20.0)

        # Error weights within this component
        self.cross_track_weight = self.config.get('cross_track_weight', 1.0)
        self.heading_weight = self.config.get('heading_weight', 0.5)
        self.pitch_weight = self.config.get('pitch_weight', 0.3)

        # Progress reward (bonus for advancing along path)
        self.progress_weight = self.config.get('progress_weight', 0.5)
        self.previous_progress = 0.0

    def reset(self) -> None:
        self.previous_progress = 0.0

    def compute(
        self,
        state: Dict[str, Any],
        action: np.ndarray,
        next_state: Dict[str, Any]
    ) -> float:
        """
        Compute tracking reward.

        Expected next_state keys:
            - cross_track_error: float (meters)
            - heading_error: float (radians)
            - pitch_error: float (radians, optional)
            - progress: float (path parameter, optional)
        """
        reward = 0.0

        # Cross-track error penalty (normalized)
        cross_track_error = next_state.get('cross_track_error', 0.0)
        normalized_cte = min(abs(cross_track_error) / self.max_cross_track_error, 1.0)
        reward -= self.cross_track_weight * (normalized_cte ** 2)

        # Heading error penalty (normalized by pi)
        heading_error = next_state.get('heading_error', 0.0)
        normalized_he = min(abs(heading_error) / np.pi, 1.0)
        reward -= self.heading_weight * (normalized_he ** 2)

        # Pitch error penalty (normalized by pi/2)
        pitch_error = next_state.get('pitch_error', 0.0)
        normalized_pe = min(abs(pitch_error) / (np.pi / 2), 1.0)
        reward -= self.pitch_weight * (normalized_pe ** 2)

        # Progress reward
        if self.progress_weight > 0:
            progress = next_state.get('progress', 0.0)
            progress_delta = progress - self.previous_progress
            if progress_delta > 0:
                reward += self.progress_weight * progress_delta
            self.previous_progress = progress

        return reward

    def get_info(self, next_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'cross_track_error': next_state.get('cross_track_error', 0.0),
            'heading_error': next_state.get('heading_error', 0.0),
            'pitch_error': next_state.get('pitch_error', 0.0),
            'progress': next_state.get('progress', 0.0),
        }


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

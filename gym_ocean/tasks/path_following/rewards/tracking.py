"""
Tracking reward component for path following.

Rewards accurate path following.
"""

from typing import Any, Dict
import numpy as np

from ....envs.rewards.reward_component import RewardComponent


class TrackingReward(RewardComponent):
    """
    Reward for tracking accuracy (path following).

    Computes reward based on:
    - Cross-track error (lateral deviation from path) - optional
    - Heading error (alignment with path direction)
    - Pitch error (vertical alignment)
    - Progress along path (optional)

    The reward is negative (penalty) for errors, with larger errors
    receiving larger penalties.

    Configuration:
        use_cross_track_error: bool = True
            If False, disables cross-track error penalty (gym_auv style).
            gym_auv only uses heading/pitch errors because LOS guidance
            already incorporates cross-track information.
        use_normalized_errors: bool = False
            If True, expects chi_error and upsilon_error already normalized
            to [-1, 1] (gym_auv style). Otherwise normalizes internally.
    """

    name = 'tracking'
    default_weight = 1.0
    description = "Rewards accurate path/trajectory tracking"

    def _setup(self) -> None:
        # Maximum cross-track error for normalization
        self.max_cross_track_error = self.config.get('max_cross_track_error', 20.0)

        # Whether to use cross-track error penalty
        # gym_auv style: False (only heading/pitch errors)
        self.use_cross_track_error = self.config.get('use_cross_track_error', True)

        # Whether errors are pre-normalized (gym_auv provides chi_error in [-1,1])
        self.use_normalized_errors = self.config.get('use_normalized_errors', False)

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
            - heading_error: float (radians) or chi_error: float (normalized)
            - pitch_error: float (radians) or upsilon_error: float (normalized)
            - progress: float (path parameter, optional)
        """
        reward = 0.0

        # Cross-track error penalty (normalized) - optional
        if self.use_cross_track_error:
            cross_track_error = next_state.get('cross_track_error', 0.0)
            normalized_cte = min(abs(cross_track_error) / self.max_cross_track_error, 1.0)
            reward -= self.cross_track_weight * (normalized_cte ** 2)

        # Heading error penalty
        if self.use_normalized_errors:
            # gym_auv style: chi_error already in [-1, 1]
            chi_error = next_state.get('chi_error', 0.0)
            normalized_he = np.clip(abs(chi_error), 0.0, 1.0)
        else:
            # Standard: normalize heading_error by pi
            heading_error = next_state.get('heading_error', 0.0)
            normalized_he = min(abs(heading_error) / np.pi, 1.0)
        reward -= self.heading_weight * (normalized_he ** 2)

        # Pitch error penalty
        if self.use_normalized_errors:
            # gym_auv style: upsilon_error already in [-1, 1]
            upsilon_error = next_state.get('upsilon_error', 0.0)
            normalized_pe = np.clip(abs(upsilon_error), 0.0, 1.0)
        else:
            # Standard: normalize pitch_error by pi/2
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

"""
Residual RL Wrapper.

Interprets the RL agent's output as a *residual correction* on top of a
classical baseline controller:

    u_final = clip(u_baseline + scale * u_residual, lo, hi)

The wrapper is transparent to the rest of the training pipeline: it
exposes the same ``gym.Env`` interface (with an optionally augmented
observation space) and can be stacked with SafeRLWrapper or any other
Gymnasium wrapper.

Example::

    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.envs.wrappers.residual import (
        ResidualRLWrapper, create_baseline_controller,
    )

    env = TerrainFollowingEnv(env_config=config)
    baseline = create_baseline_controller('los_pid')
    env = ResidualRLWrapper(env, baseline, residual_scale=0.3)

    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(residual_action)
    # info['baseline_action'], info['residual_action'], info['combined_action']
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from .baseline_adapters import BaselineController


class ResidualRLWrapper(gym.Wrapper):
    """Wrapper that combines a baseline controller with a learned residual.

    Parameters
    ----------
    env : gym.Env
        An AUV environment (must be a ``BaseAUVEnv`` subclass).
    baseline_controller : BaselineController
        Classical controller whose output serves as the action centre.
    residual_scale : float
        Maximum magnitude of the residual relative to action range.
        E.g. 0.3 means the RL agent can shift each action dimension by
        at most ±30 % of its full range.
    augment_obs : bool
        If *True* the observation is extended with the baseline action
        and the baseline's heading / pitch errors (when available).
    residual_penalty : float
        Coefficient for an L2 penalty on the residual action added to
        the reward.  Set to 0.0 (default) to disable.
    """

    def __init__(
        self,
        env: gym.Env,
        baseline_controller: BaselineController,
        residual_scale: float = 0.3,
        augment_obs: bool = True,
        residual_penalty: float = 0.0,
    ):
        super().__init__(env)
        self.baseline = baseline_controller
        self.residual_scale = residual_scale
        self.augment_obs = augment_obs
        self.residual_penalty = residual_penalty

        self._action_dim = self.env.action_space.shape[0]
        self._action_low = self.env.action_space.low
        self._action_high = self.env.action_space.high

        self._last_baseline_action = np.zeros(self._action_dim, dtype=np.float32)

        # The RL agent outputs residual in [-1, 1] (same shape as base env)
        self.action_space = gym.spaces.Box(
            low=-np.ones(self._action_dim, dtype=np.float32),
            high=np.ones(self._action_dim, dtype=np.float32),
            dtype=np.float32,
        )

        if self.augment_obs:
            orig_obs = self.env.observation_space
            extra_dim = self._action_dim  # baseline action
            aug_low = np.concatenate([orig_obs.low, -np.ones(extra_dim, dtype=np.float32)])
            aug_high = np.concatenate([orig_obs.high, np.ones(extra_dim, dtype=np.float32)])
            self.observation_space = gym.spaces.Box(
                low=aug_low, high=aug_high, dtype=np.float32,
            )

        # Cumulative stats for episode-level logging
        self._episode_residual_norms: list[float] = []

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.baseline.reset()
        self._last_baseline_action = np.zeros(self._action_dim, dtype=np.float32)
        self._episode_residual_norms = []

        if self.augment_obs:
            obs = self._augment_obs(obs)

        info['baseline_action'] = self._last_baseline_action.copy()
        return obs, info

    def step(
        self, residual_action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        residual_action = np.asarray(residual_action, dtype=np.float32)

        # 1. Baseline action (in env action-space range)
        baseline_action = self.baseline.compute_action(self.env)
        baseline_action = np.asarray(baseline_action, dtype=np.float32)

        # 2. Scale the residual into the action range
        action_range = self._action_high - self._action_low
        scaled_residual = residual_action * self.residual_scale * action_range

        # 3. Combine and clip
        combined = np.clip(
            baseline_action + scaled_residual,
            self._action_low,
            self._action_high,
        )

        # 4. Step the underlying environment
        obs, reward, terminated, truncated, info = self.env.step(combined)

        # 5. Optional residual penalty
        residual_norm = float(np.linalg.norm(residual_action))
        if self.residual_penalty > 0.0:
            reward -= self.residual_penalty * residual_norm

        # 6. Logging
        self._last_baseline_action = baseline_action.copy()
        self._episode_residual_norms.append(residual_norm)

        info['baseline_action'] = baseline_action
        info['residual_action'] = residual_action
        info['combined_action'] = combined
        info['residual_norm'] = residual_norm
        info['residual_scale'] = self.residual_scale
        info['baseline_info'] = self.baseline.get_info()

        if terminated or truncated:
            norms = self._episode_residual_norms
            info.setdefault('episode', {})
            info['episode']['mean_residual_norm'] = float(np.mean(norms)) if norms else 0.0
            info['episode']['max_residual_norm'] = float(np.max(norms)) if norms else 0.0
            info['episode']['residual_active_ratio'] = float(
                np.mean([n > 0.05 for n in norms])
            ) if norms else 0.0

        # 7. Augment observation
        if self.augment_obs:
            obs = self._augment_obs(obs)

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        """Append baseline action to the observation vector."""
        return np.concatenate([obs, self._last_baseline_action]).astype(np.float32)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def wrap_residual_rl(
    env: gym.Env,
    baseline_name: str = 'los_pid',
    baseline_config: Optional[Dict[str, Any]] = None,
    residual_scale: float = 0.3,
    augment_obs: bool = True,
    residual_penalty: float = 0.0,
) -> ResidualRLWrapper:
    """One-liner to wrap an AUV env for residual RL training.

    Args:
        env: A BaseAUVEnv instance.
        baseline_name: ``'pid'`` or ``'los_pid'``.
        baseline_config: Forwarded to the baseline controller factory.
        residual_scale: Maximum relative residual magnitude.
        augment_obs: Whether to append baseline action to obs.
        residual_penalty: L2 penalty coefficient on residual.

    Returns:
        A ``ResidualRLWrapper`` ready for SB3 training.
    """
    from .baseline_adapters import create_baseline_controller

    baseline = create_baseline_controller(baseline_name, baseline_config)
    return ResidualRLWrapper(
        env,
        baseline_controller=baseline,
        residual_scale=residual_scale,
        augment_obs=augment_obs,
        residual_penalty=residual_penalty,
    )

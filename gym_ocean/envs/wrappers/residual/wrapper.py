"""
Residual RL Wrappers.

Two modes of operation:

**1. Standard Residual (ResidualRLWrapper)**

    u_final = clip(u_baseline + scale * u_residual, lo, hi)

**2. Adaptive Blending (AdaptiveResidualRLWrapper)**

Inspired by DR-MPC (Han et al., IEEE RA-L 2025), learns a
state-conditioned gate ``g(s) in [0,1]``:

    u_final = clip(g(s) * u_rl + (1-g(s)) * u_baseline, lo, hi)

When ``g ~ 0`` the system follows the baseline controller; when
``g ~ 1`` the RL policy takes over.

Example::

    from gym_ocean.envs import PathFollowingEnv
    from gym_ocean.envs.wrappers.residual import (
        AdaptiveResidualRLWrapper, create_baseline_controller,
    )

    env = PathFollowingEnv(env_config=config)
    baseline = create_baseline_controller('pid')
    env = AdaptiveResidualRLWrapper(env, baseline)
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


class AdaptiveResidualRLWrapper(gym.Wrapper):
    """Wrapper with learned state-conditioned blending (DR-MPC style).

    Instead of ``u = u_base + scale * delta_u``, this wrapper uses:

        g = gate_fn(obs)             # scalar in [0, 1]
        u = g * u_rl + (1-g) * u_base

    The RL policy now outputs *full actions* (not residuals) in the
    native action space.  The gating network decides how much to
    trust the RL output vs the baseline.

    During training the gate ``g`` is computed inside the SB3
    feature extractor (``AdaptiveResidualExtractor``), and the value
    is passed through the info dict for logging only.  This wrapper
    keeps a *NumPy-level fallback* gate for evaluation without the
    custom extractor.

    Parameters
    ----------
    env : gym.Env
        An AUV environment.
    baseline_controller : BaselineController
        Classical controller.
    augment_obs : bool
        If True append baseline action to observation.
    residual_penalty : float
        L2 penalty on the deviation from baseline.
    gate_init_beta : float
        Initial bias for the gating network (negative = favour baseline).
    """

    def __init__(
        self,
        env: gym.Env,
        baseline_controller: 'BaselineController',
        augment_obs: bool = True,
        residual_penalty: float = 0.0,
        gate_init_beta: float = -2.0,
    ):
        super().__init__(env)
        self.baseline = baseline_controller
        self.augment_obs = augment_obs
        self.residual_penalty = residual_penalty
        self.gate_init_beta = gate_init_beta

        self._action_dim = self.env.action_space.shape[0]
        self._action_low = self.env.action_space.low
        self._action_high = self.env.action_space.high

        self._last_baseline_action = np.zeros(self._action_dim, dtype=np.float32)
        self._last_gate_value = 0.0

        # RL outputs actions in the same space as the environment
        self.action_space = gym.spaces.Box(
            low=self._action_low.copy(),
            high=self._action_high.copy(),
            dtype=np.float32,
        )

        if self.augment_obs:
            orig_obs = self.env.observation_space
            extra_dim = self._action_dim
            aug_low = np.concatenate([orig_obs.low, -np.ones(extra_dim, dtype=np.float32)])
            aug_high = np.concatenate([orig_obs.high, np.ones(extra_dim, dtype=np.float32)])
            self.observation_space = gym.spaces.Box(
                low=aug_low, high=aug_high, dtype=np.float32,
            )

        self._episode_gate_values: list[float] = []
        self._episode_residual_norms: list[float] = []

        # Lazy-init numpy gate (used only when no SB3 extractor)
        self._numpy_gate = None

    def _get_gate_value(self, obs: np.ndarray) -> float:
        """Compute gate via the gating network (numpy path)."""
        try:
            from .gating import GatingNetwork, TORCH_AVAILABLE
        except ImportError:
            TORCH_AVAILABLE = False

        if not TORCH_AVAILABLE:
            return 0.0

        if self._numpy_gate is None:
            obs_dim = int(np.prod(self.observation_space.shape)) if self.augment_obs \
                else int(np.prod(self.env.observation_space.shape))
            self._numpy_gate = GatingNetwork(
                input_dim=obs_dim,
                init_beta=self.gate_init_beta,
            )
        return self._numpy_gate.get_gate_value(obs)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.baseline.reset()
        self._last_baseline_action = np.zeros(self._action_dim, dtype=np.float32)
        self._last_gate_value = 0.0
        self._episode_gate_values = []
        self._episode_residual_norms = []

        if self.augment_obs:
            obs = self._augment_obs(obs)

        info['baseline_action'] = self._last_baseline_action.copy()
        info['gate_value'] = self._last_gate_value
        return obs, info

    def step(
        self, rl_action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        rl_action = np.asarray(rl_action, dtype=np.float32)

        baseline_action = self.baseline.compute_action(self.env)
        baseline_action = np.asarray(baseline_action, dtype=np.float32)

        # Gate value (numpy fallback; during SB3 training the
        # AdaptiveResidualExtractor provides the true gradient path)
        if self.augment_obs:
            obs_for_gate = self._augment_obs_raw(
                self._last_obs if hasattr(self, '_last_obs') else
                np.zeros(self.env.observation_space.shape[0], dtype=np.float32),
                baseline_action,
            )
        else:
            obs_for_gate = getattr(self, '_last_obs',
                                    np.zeros(self.env.observation_space.shape[0], dtype=np.float32))

        g = self._get_gate_value(obs_for_gate)

        combined = np.clip(
            g * rl_action + (1.0 - g) * baseline_action,
            self._action_low,
            self._action_high,
        )

        obs, reward, terminated, truncated, info = self.env.step(combined)
        self._last_obs = obs.copy()

        residual_norm = float(np.linalg.norm(rl_action - baseline_action))
        if self.residual_penalty > 0.0:
            reward -= self.residual_penalty * residual_norm

        self._last_baseline_action = baseline_action.copy()
        self._last_gate_value = g
        self._episode_gate_values.append(g)
        self._episode_residual_norms.append(residual_norm)

        info['baseline_action'] = baseline_action
        info['rl_action'] = rl_action
        info['combined_action'] = combined
        info['gate_value'] = g
        info['residual_norm'] = residual_norm
        info['baseline_info'] = self.baseline.get_info()

        if terminated or truncated:
            norms = self._episode_residual_norms
            gates = self._episode_gate_values
            info.setdefault('episode', {})
            info['episode']['mean_residual_norm'] = float(np.mean(norms)) if norms else 0.0
            info['episode']['max_residual_norm'] = float(np.max(norms)) if norms else 0.0
            info['episode']['mean_gate_value'] = float(np.mean(gates)) if gates else 0.0
            info['episode']['max_gate_value'] = float(np.max(gates)) if gates else 0.0
            info['episode']['residual_active_ratio'] = float(
                np.mean([n > 0.05 for n in norms])
            ) if norms else 0.0

        if self.augment_obs:
            obs = self._augment_obs(obs)

        return obs, reward, terminated, truncated, info

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, self._last_baseline_action]).astype(np.float32)

    def _augment_obs_raw(self, obs: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, baseline]).astype(np.float32)

    def set_gate_network(self, gate_net) -> None:
        """Inject a trained GatingNetwork for evaluation."""
        self._numpy_gate = gate_net


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------

def wrap_residual_rl(
    env: gym.Env,
    baseline_name: str = 'los_pid',
    baseline_config: Optional[Dict[str, Any]] = None,
    residual_scale: float = 0.3,
    augment_obs: bool = True,
    residual_penalty: float = 0.0,
    mode: str = 'additive',
    gate_init_beta: float = -2.0,
) -> gym.Wrapper:
    """One-liner to wrap an AUV env for residual RL training.

    Args:
        env: A BaseAUVEnv instance.
        baseline_name: Controller name (see ``create_baseline_controller``).
        baseline_config: Forwarded to the baseline controller factory.
        residual_scale: Maximum relative residual magnitude (additive mode).
        augment_obs: Whether to append baseline action to obs.
        residual_penalty: L2 penalty coefficient on residual.
        mode: ``'additive'`` for standard residual, ``'adaptive'`` for
              learned gating (DR-MPC style).
        gate_init_beta: Initial gating bias (adaptive mode only).

    Returns:
        A wrapped environment ready for SB3 training.
    """
    from .baseline_adapters import create_baseline_controller

    baseline = create_baseline_controller(baseline_name, baseline_config)

    if mode == 'adaptive':
        return AdaptiveResidualRLWrapper(
            env,
            baseline_controller=baseline,
            augment_obs=augment_obs,
            residual_penalty=residual_penalty,
            gate_init_beta=gate_init_beta,
        )

    return ResidualRLWrapper(
        env,
        baseline_controller=baseline,
        residual_scale=residual_scale,
        augment_obs=augment_obs,
        residual_penalty=residual_penalty,
    )

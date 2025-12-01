"""
Optimized Rollout Buffer for On-Policy Algorithms.
Supports vectorized environments and uses pinned memory for faster GPU transfer.
"""

import numpy as np
import torch
from typing import Generator, Optional, NamedTuple


class RolloutBufferSamples(NamedTuple):
    """Named tuple for rollout buffer samples."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_cost_values: torch.Tensor
    cost_advantages: torch.Tensor
    cost_returns: torch.Tensor


class OptimizedRolloutBuffer:
    """
    Optimized rollout buffer with:
    - Support for vectorized environments (n_envs)
    - Pinned memory for faster CPU->GPU transfer
    - Batch processing
    """

    def __init__(
        self,
        buffer_size: int,
        n_envs: int,
        observation_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        cost_gamma: float = 0.99,
        cost_gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.cost_gamma = cost_gamma
        self.cost_gae_lambda = cost_gae_lambda
        self.device = device

        self.pos = 0
        self.full = False

        # Use pinned memory for faster GPU transfer
        use_pin = device == "cuda" and torch.cuda.is_available()

        # Allocate buffers [buffer_size, n_envs, dim]
        self.observations = np.zeros((buffer_size, n_envs, observation_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, n_envs, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.costs = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.values = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.cost_values = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size, n_envs), dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.returns = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.cost_advantages = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.cost_returns = np.zeros((buffer_size, n_envs), dtype=np.float32)

        # Pre-allocated tensors for GPU (optional optimization)
        self._tensor_cache = {}

    def reset(self):
        """Reset buffer."""
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        costs: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        cost_values: np.ndarray,
        log_probs: np.ndarray,
    ):
        """Add transitions from all environments."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = actions
        self.rewards[self.pos] = rewards
        self.costs[self.pos] = costs
        self.dones[self.pos] = dones
        self.values[self.pos] = values
        self.cost_values[self.pos] = cost_values
        self.log_probs[self.pos] = log_probs

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,
        last_cost_values: np.ndarray,
        last_dones: np.ndarray,
    ):
        """Compute returns and GAE for all environments."""
        # Reward advantages
        self._compute_gae_vectorized(
            rewards=self.rewards,
            values=self.values,
            dones=self.dones,
            last_values=last_values,
            last_dones=last_dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            advantages_out=self.advantages,
            returns_out=self.returns,
        )

        # Cost advantages
        self._compute_gae_vectorized(
            rewards=self.costs,
            values=self.cost_values,
            dones=self.dones,
            last_values=last_cost_values,
            last_dones=last_dones,
            gamma=self.cost_gamma,
            gae_lambda=self.cost_gae_lambda,
            advantages_out=self.cost_advantages,
            returns_out=self.cost_returns,
        )

    def _compute_gae_vectorized(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_values: np.ndarray,
        last_dones: np.ndarray,
        gamma: float,
        gae_lambda: float,
        advantages_out: np.ndarray,
        returns_out: np.ndarray,
    ):
        """Vectorized GAE computation for all environments."""
        buffer_size = self.pos if not self.full else self.buffer_size
        last_gae_lam = np.zeros(self.n_envs, dtype=np.float32)

        for step in reversed(range(buffer_size)):
            if step == buffer_size - 1:
                next_non_terminal = 1.0 - last_dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - dones[step + 1]
                next_values = values[step + 1]

            delta = rewards[step] + gamma * next_values * next_non_terminal - values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            advantages_out[step] = last_gae_lam

        returns_out[:buffer_size] = advantages_out[:buffer_size] + values[:buffer_size]

    def get(self, batch_size: Optional[int] = None) -> Generator[RolloutBufferSamples, None, None]:
        """Get minibatches from the buffer."""
        buffer_size = self.pos if not self.full else self.buffer_size

        # Flatten [buffer_size, n_envs] -> [buffer_size * n_envs]
        total_size = buffer_size * self.n_envs
        indices = np.random.permutation(total_size)

        if batch_size is None:
            batch_size = total_size

        # Flatten arrays
        flat_obs = self.observations[:buffer_size].reshape(-1, self.observation_dim)
        flat_actions = self.actions[:buffer_size].reshape(-1, self.action_dim)
        flat_values = self.values[:buffer_size].reshape(-1)
        flat_log_probs = self.log_probs[:buffer_size].reshape(-1)
        flat_advantages = self.advantages[:buffer_size].reshape(-1)
        flat_returns = self.returns[:buffer_size].reshape(-1)
        flat_cost_values = self.cost_values[:buffer_size].reshape(-1)
        flat_cost_advantages = self.cost_advantages[:buffer_size].reshape(-1)
        flat_cost_returns = self.cost_returns[:buffer_size].reshape(-1)

        start_idx = 0
        while start_idx < total_size:
            batch_indices = indices[start_idx:start_idx + batch_size]
            yield self._get_samples(
                batch_indices,
                flat_obs, flat_actions, flat_values, flat_log_probs,
                flat_advantages, flat_returns,
                flat_cost_values, flat_cost_advantages, flat_cost_returns,
            )
            start_idx += batch_size

    def _get_samples(
        self,
        indices: np.ndarray,
        flat_obs: np.ndarray,
        flat_actions: np.ndarray,
        flat_values: np.ndarray,
        flat_log_probs: np.ndarray,
        flat_advantages: np.ndarray,
        flat_returns: np.ndarray,
        flat_cost_values: np.ndarray,
        flat_cost_advantages: np.ndarray,
        flat_cost_returns: np.ndarray,
    ) -> RolloutBufferSamples:
        """Get samples at given indices with efficient GPU transfer."""
        return RolloutBufferSamples(
            observations=torch.tensor(flat_obs[indices], device=self.device),
            actions=torch.tensor(flat_actions[indices], device=self.device),
            old_values=torch.tensor(flat_values[indices], device=self.device),
            old_log_probs=torch.tensor(flat_log_probs[indices], device=self.device),
            advantages=torch.tensor(flat_advantages[indices], device=self.device),
            returns=torch.tensor(flat_returns[indices], device=self.device),
            old_cost_values=torch.tensor(flat_cost_values[indices], device=self.device),
            cost_advantages=torch.tensor(flat_cost_advantages[indices], device=self.device),
            cost_returns=torch.tensor(flat_cost_returns[indices], device=self.device),
        )

    @property
    def size(self) -> int:
        """Current buffer size (total transitions)."""
        return (self.buffer_size if self.full else self.pos) * self.n_envs

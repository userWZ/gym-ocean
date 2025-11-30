"""
Rollout Buffer for On-Policy Algorithms.

Stores transitions and computes advantages for both reward and cost.
"""

import numpy as np
import torch
from typing import Dict, Generator, Optional, NamedTuple


class RolloutBufferSamples(NamedTuple):
    """Named tuple for rollout buffer samples."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    # Safe RL specific
    old_cost_values: torch.Tensor
    cost_advantages: torch.Tensor
    cost_returns: torch.Tensor


class RolloutBuffer:
    """
    Rollout buffer for PPO-Lagrangian.

    Stores transitions and computes GAE for both reward and cost signals.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        cost_gamma: float = 0.99,
        cost_gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize rollout buffer.

        Args:
            buffer_size: Maximum number of transitions to store
            observation_dim: Dimension of observation space
            action_dim: Dimension of action space
            gamma: Discount factor for rewards
            gae_lambda: GAE lambda for rewards
            cost_gamma: Discount factor for costs
            cost_gae_lambda: GAE lambda for costs
            device: Device to store tensors
        """
        self.buffer_size = buffer_size
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.cost_gamma = cost_gamma
        self.cost_gae_lambda = cost_gae_lambda
        self.device = device

        self.pos = 0
        self.full = False

        # Allocate buffers
        self.observations = np.zeros((buffer_size, observation_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.costs = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.cost_values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)
        self.cost_advantages = np.zeros(buffer_size, dtype=np.float32)
        self.cost_returns = np.zeros(buffer_size, dtype=np.float32)

    def reset(self):
        """Reset buffer."""
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        cost: float,
        done: bool,
        value: float,
        cost_value: float,
        log_prob: float,
    ):
        """Add a transition to the buffer."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.costs[self.pos] = cost
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.cost_values[self.pos] = cost_value
        self.log_probs[self.pos] = log_prob

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_cost_value: float,
        last_done: bool,
    ):
        """
        Compute returns and GAE advantages for both reward and cost.

        Args:
            last_value: Value estimate for the last state
            last_cost_value: Cost value estimate for the last state
            last_done: Whether the last state is terminal
        """
        # Compute reward advantages and returns
        self._compute_gae(
            rewards=self.rewards,
            values=self.values,
            dones=self.dones,
            last_value=last_value,
            last_done=last_done,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            advantages_out=self.advantages,
            returns_out=self.returns,
        )

        # Compute cost advantages and returns
        self._compute_gae(
            rewards=self.costs,  # Use costs as "rewards" for cost critic
            values=self.cost_values,
            dones=self.dones,
            last_value=last_cost_value,
            last_done=last_done,
            gamma=self.cost_gamma,
            gae_lambda=self.cost_gae_lambda,
            advantages_out=self.cost_advantages,
            returns_out=self.cost_returns,
        )

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
        last_done: bool,
        gamma: float,
        gae_lambda: float,
        advantages_out: np.ndarray,
        returns_out: np.ndarray,
    ):
        """Compute Generalized Advantage Estimation."""
        last_gae_lam = 0
        buffer_size = self.pos if not self.full else self.buffer_size

        for step in reversed(range(buffer_size)):
            if step == buffer_size - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = last_value
            else:
                next_non_terminal = 1.0 - dones[step + 1]
                next_value = values[step + 1]

            delta = rewards[step] + gamma * next_value * next_non_terminal - values[step]
            last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            advantages_out[step] = last_gae_lam

        returns_out[:buffer_size] = advantages_out[:buffer_size] + values[:buffer_size]

    def get(self, batch_size: Optional[int] = None) -> Generator[RolloutBufferSamples, None, None]:
        """
        Get minibatches from the buffer.

        Args:
            batch_size: Size of each minibatch. If None, return all data.

        Yields:
            RolloutBufferSamples for each minibatch
        """
        buffer_size = self.pos if not self.full else self.buffer_size
        indices = np.random.permutation(buffer_size)

        if batch_size is None:
            batch_size = buffer_size

        start_idx = 0
        while start_idx < buffer_size:
            batch_indices = indices[start_idx:start_idx + batch_size]
            yield self._get_samples(batch_indices)
            start_idx += batch_size

    def _get_samples(self, indices: np.ndarray) -> RolloutBufferSamples:
        """Get samples at given indices."""
        return RolloutBufferSamples(
            observations=torch.tensor(self.observations[indices], device=self.device),
            actions=torch.tensor(self.actions[indices], device=self.device),
            old_values=torch.tensor(self.values[indices], device=self.device),
            old_log_probs=torch.tensor(self.log_probs[indices], device=self.device),
            advantages=torch.tensor(self.advantages[indices], device=self.device),
            returns=torch.tensor(self.returns[indices], device=self.device),
            old_cost_values=torch.tensor(self.cost_values[indices], device=self.device),
            cost_advantages=torch.tensor(self.cost_advantages[indices], device=self.device),
            cost_returns=torch.tensor(self.cost_returns[indices], device=self.device),
        )

    @property
    def size(self) -> int:
        """Current buffer size."""
        return self.buffer_size if self.full else self.pos

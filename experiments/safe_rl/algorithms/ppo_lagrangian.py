"""
PPO-Lagrangian Algorithm for Constrained Reinforcement Learning.

This implementation extends PPO with Lagrangian relaxation for handling
cost constraints in a principled way.

Reference:
    Ray et al., "Benchmarking Safe Exploration in Deep Reinforcement Learning"
    https://cdn.openai.com/safexp-short.pdf
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, Optional, Tuple, List
import time

from .buffer import RolloutBuffer


class ActorCritic(nn.Module):
    """
    Actor-Critic network with separate value heads for reward and cost.

    Architecture:
        - Shared feature extractor (optional)
        - Policy head (Actor): outputs mean and log_std for Gaussian policy
        - Value head (Critic): outputs state value V(s)
        - Cost Value head: outputs cost value Vc(s)
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: str = "tanh",
        log_std_init: float = 0.0,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        """
        Initialize Actor-Critic network.

        Args:
            observation_dim: Dimension of observation space
            action_dim: Dimension of action space
            hidden_dims: Hidden layer dimensions
            activation: Activation function ('tanh' or 'relu')
            log_std_init: Initial value for log standard deviation
            log_std_min: Minimum log standard deviation
            log_std_max: Maximum log standard deviation
        """
        super().__init__()

        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Activation function
        if activation == "tanh":
            act_fn = nn.Tanh
        elif activation == "relu":
            act_fn = nn.ReLU
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Build policy network
        policy_layers = []
        prev_dim = observation_dim
        for hidden_dim in hidden_dims:
            policy_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                act_fn(),
            ])
            prev_dim = hidden_dim

        self.policy_net = nn.Sequential(*policy_layers)
        self.policy_mean = nn.Linear(prev_dim, action_dim)
        self.policy_log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

        # Build value network (for reward)
        value_layers = []
        prev_dim = observation_dim
        for hidden_dim in hidden_dims:
            value_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                act_fn(),
            ])
            prev_dim = hidden_dim
        value_layers.append(nn.Linear(prev_dim, 1))

        self.value_net = nn.Sequential(*value_layers)

        # Build cost value network
        cost_value_layers = []
        prev_dim = observation_dim
        for hidden_dim in hidden_dims:
            cost_value_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                act_fn(),
            ])
            prev_dim = hidden_dim
        cost_value_layers.append(nn.Linear(prev_dim, 1))

        self.cost_value_net = nn.Sequential(*cost_value_layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

        # Policy output layer with smaller gain
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.01)
        nn.init.constant_(self.policy_mean.bias, 0.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            obs: Observations [batch_size, obs_dim]

        Returns:
            action_mean: Mean of action distribution
            value: State value
            cost_value: Cost value
        """
        # Policy
        policy_features = self.policy_net(obs)
        action_mean = self.policy_mean(policy_features)

        # Values
        value = self.value_net(obs).squeeze(-1)
        cost_value = self.cost_value_net(obs).squeeze(-1)

        return action_mean, value, cost_value

    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action from policy.

        Args:
            obs: Observations
            deterministic: If True, return mean action

        Returns:
            action: Sampled or mean action
            log_prob: Log probability of action
            value: State value
            cost_value: Cost value
        """
        action_mean, value, cost_value = self.forward(obs)

        # Clamp log_std
        log_std = torch.clamp(self.policy_log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        if deterministic:
            action = action_mean
            log_prob = torch.zeros(obs.shape[0], device=obs.device)
        else:
            dist = Normal(action_mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob, value, cost_value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for given observations.

        Args:
            obs: Observations
            actions: Actions to evaluate

        Returns:
            log_prob: Log probability of actions
            entropy: Policy entropy
            value: State values
            cost_value: Cost values
        """
        action_mean, value, cost_value = self.forward(obs)

        log_std = torch.clamp(self.policy_log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        dist = Normal(action_mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy, value, cost_value


class PPOLagrangian:
    """
    PPO-Lagrangian algorithm for constrained RL.

    Extends PPO with:
    - Cost value function for estimating expected cumulative cost
    - Lagrange multiplier for constraint enforcement
    - Modified policy objective: max J(π) - λ * (Jc(π) - d)

    where:
    - J(π): Expected cumulative reward
    - Jc(π): Expected cumulative cost
    - d: Cost limit (constraint threshold)
    - λ: Lagrange multiplier (learned)
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        # PPO hyperparameters
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        clip_range_vf: Optional[float] = None,
        entropy_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        # Lagrangian hyperparameters
        cost_limit: float = 25.0,
        lagrangian_multiplier_init: float = 0.001,
        lagrangian_multiplier_lr: float = 0.01,
        lagrangian_upper_bound: Optional[float] = None,
        # Cost value function
        cost_gamma: float = 0.99,
        cost_gae_lambda: float = 0.95,
        cost_vf_coef: float = 0.5,
        # Network architecture
        hidden_dims: List[int] = [256, 256],
        activation: str = "tanh",
        # Device
        device: str = "cpu",
    ):
        """
        Initialize PPO-Lagrangian.

        Args:
            observation_dim: Dimension of observation space
            action_dim: Dimension of action space
            lr_actor: Learning rate for actor (policy)
            lr_critic: Learning rate for critics (value functions)
            gamma: Discount factor for rewards
            gae_lambda: GAE lambda for rewards
            clip_range: PPO clip range
            clip_range_vf: Clip range for value function (None = no clipping)
            entropy_coef: Entropy bonus coefficient
            vf_coef: Value function loss coefficient
            max_grad_norm: Maximum gradient norm for clipping
            n_epochs: Number of epochs per update
            batch_size: Minibatch size
            cost_limit: Per-episode cost constraint threshold
            lagrangian_multiplier_init: Initial Lagrange multiplier
            lagrangian_multiplier_lr: Learning rate for Lagrange multiplier
            lagrangian_upper_bound: Upper bound for Lagrange multiplier
            cost_gamma: Discount factor for costs
            cost_gae_lambda: GAE lambda for costs
            cost_vf_coef: Cost value function loss coefficient
            hidden_dims: Hidden layer dimensions
            activation: Activation function
            device: Device for computation
        """
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.device = device

        # PPO hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size

        # Lagrangian hyperparameters
        self.cost_limit = cost_limit
        self.lagrangian_multiplier_lr = lagrangian_multiplier_lr
        self.lagrangian_upper_bound = lagrangian_upper_bound

        # Cost value function
        self.cost_gamma = cost_gamma
        self.cost_gae_lambda = cost_gae_lambda
        self.cost_vf_coef = cost_vf_coef

        # Create Actor-Critic network
        self.actor_critic = ActorCritic(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
            activation=activation,
        ).to(device)

        # Optimizers
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=lr_actor)

        # Lagrange multiplier (log-space for positivity)
        self.log_lagrangian_multiplier = torch.tensor(
            np.log(max(lagrangian_multiplier_init, 1e-8)),
            dtype=torch.float32,
            device=device,
            requires_grad=False,
        )

        # Training statistics
        self.num_updates = 0

    @property
    def lagrangian_multiplier(self) -> float:
        """Current Lagrange multiplier value."""
        return torch.exp(self.log_lagrangian_multiplier).item()

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Predict action for given observation.

        Args:
            obs: Observation
            deterministic: If True, return mean action

        Returns:
            action: Action to take
            info: Additional info (value, cost_value, log_prob)
        """
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
            if obs_tensor.dim() == 1:
                obs_tensor = obs_tensor.unsqueeze(0)

            action, log_prob, value, cost_value = self.actor_critic.get_action(
                obs_tensor, deterministic=deterministic
            )

            action = action.cpu().numpy().squeeze(0)
            info = {
                "value": value.cpu().numpy().item(),
                "cost_value": cost_value.cpu().numpy().item(),
                "log_prob": log_prob.cpu().numpy().item(),
            }

        return action, info

    def predict_batch(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Predict actions for batch of observations (vectorized environments).

        Args:
            obs: Observations [n_envs, obs_dim]
            deterministic: If True, return mean actions

        Returns:
            actions: Actions [n_envs, act_dim]
            info: Dict with values, cost_values, log_probs arrays
        """
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)

            actions, log_probs, values, cost_values = self.actor_critic.get_action(
                obs_tensor, deterministic=deterministic
            )

            actions = actions.cpu().numpy()
            info = {
                "values": values.cpu().numpy(),
                "cost_values": cost_values.cpu().numpy(),
                "log_probs": log_probs.cpu().numpy(),
            }

        return actions, info

    def update(
        self,
        buffer: RolloutBuffer,
        episode_costs: List[float],
    ) -> Dict[str, float]:
        """
        Update policy using collected rollout.

        Args:
            buffer: Rollout buffer with collected transitions
            episode_costs: List of episode costs for Lagrange multiplier update

        Returns:
            Dictionary of training metrics
        """
        # Update Lagrange multiplier based on constraint violation
        mean_episode_cost = np.mean(episode_costs) if episode_costs else 0.0
        self._update_lagrange_multiplier(mean_episode_cost)

        # Get current Lagrange multiplier
        lagrangian = self.lagrangian_multiplier

        # Training metrics
        metrics = {
            "policy_loss": [],
            "value_loss": [],
            "cost_value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
            "lagrangian_multiplier": lagrangian,
            "mean_episode_cost": mean_episode_cost,
            "cost_violation": max(0, mean_episode_cost - self.cost_limit),
        }

        # Multiple epochs over the buffer
        for epoch in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                # Move to device
                obs = batch.observations
                actions = batch.actions
                old_log_probs = batch.old_log_probs
                advantages = batch.advantages
                returns = batch.returns
                old_values = batch.old_values
                cost_advantages = batch.cost_advantages
                cost_returns = batch.cost_returns
                old_cost_values = batch.old_cost_values

                # Normalize advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                cost_advantages = (cost_advantages - cost_advantages.mean()) / (cost_advantages.std() + 1e-8)

                # Evaluate actions
                log_probs, entropy, values, cost_values = self.actor_critic.evaluate_actions(
                    obs, actions
                )

                # Policy loss with Lagrangian
                ratio = torch.exp(log_probs - old_log_probs)

                # Combined advantage: reward advantage - lambda * cost advantage
                combined_advantages = advantages - lagrangian * cost_advantages

                # Clipped surrogate loss
                policy_loss_1 = combined_advantages * ratio
                policy_loss_2 = combined_advantages * torch.clamp(
                    ratio, 1 - self.clip_range, 1 + self.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                # Value loss
                if self.clip_range_vf is not None:
                    values_clipped = old_values + torch.clamp(
                        values - old_values, -self.clip_range_vf, self.clip_range_vf
                    )
                    value_loss_1 = (values - returns) ** 2
                    value_loss_2 = (values_clipped - returns) ** 2
                    value_loss = 0.5 * torch.max(value_loss_1, value_loss_2).mean()
                else:
                    value_loss = 0.5 * ((values - returns) ** 2).mean()

                # Cost value loss
                if self.clip_range_vf is not None:
                    cost_values_clipped = old_cost_values + torch.clamp(
                        cost_values - old_cost_values, -self.clip_range_vf, self.clip_range_vf
                    )
                    cost_value_loss_1 = (cost_values - cost_returns) ** 2
                    cost_value_loss_2 = (cost_values_clipped - cost_returns) ** 2
                    cost_value_loss = 0.5 * torch.max(cost_value_loss_1, cost_value_loss_2).mean()
                else:
                    cost_value_loss = 0.5 * ((cost_values - cost_returns) ** 2).mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    + self.cost_vf_coef * cost_value_loss
                    + self.entropy_coef * entropy_loss
                )

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Record metrics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                    clip_fraction = ((ratio - 1).abs() > self.clip_range).float().mean()

                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["cost_value_loss"].append(cost_value_loss.item())
                metrics["entropy"].append(-entropy_loss.item())
                metrics["approx_kl"].append(approx_kl.item())
                metrics["clip_fraction"].append(clip_fraction.item())

        # Average metrics
        for key in ["policy_loss", "value_loss", "cost_value_loss", "entropy", "approx_kl", "clip_fraction"]:
            metrics[key] = np.mean(metrics[key])

        self.num_updates += 1

        return metrics

    def _update_lagrange_multiplier(self, mean_episode_cost: float):
        """
        Update Lagrange multiplier based on constraint violation.

        Uses gradient ascent on the dual variable:
            λ = max(0, λ + lr * (Jc - d))

        where Jc is the mean episode cost and d is the cost limit.
        """
        # Constraint violation
        violation = mean_episode_cost - self.cost_limit

        # Update in log space for numerical stability
        # d(log λ)/dt = lr * violation / λ = lr * violation * exp(-log λ)
        with torch.no_grad():
            # Simple gradient ascent on λ: λ += lr * violation
            # In log space: log λ += lr * violation / λ
            lambda_val = torch.exp(self.log_lagrangian_multiplier)
            lambda_update = self.lagrangian_multiplier_lr * violation

            # Update λ directly, then convert back to log
            new_lambda = lambda_val + lambda_update
            new_lambda = torch.clamp(new_lambda, min=1e-8)

            if self.lagrangian_upper_bound is not None:
                new_lambda = torch.clamp(new_lambda, max=self.lagrangian_upper_bound)

            self.log_lagrangian_multiplier = torch.log(new_lambda)

    def save(self, path: str):
        """Save model to file."""
        torch.save({
            "actor_critic_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "log_lagrangian_multiplier": self.log_lagrangian_multiplier,
            "num_updates": self.num_updates,
        }, path)

    def load(self, path: str):
        """Load model from file."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint["actor_critic_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.log_lagrangian_multiplier = checkpoint["log_lagrangian_multiplier"]
        self.num_updates = checkpoint["num_updates"]

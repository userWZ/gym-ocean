"""
TDC-LPPO: Terrain-Dynamic-Constrained Lagrangian PPO.

自研 Safe RL 主算法，面向地形跟踪任务：
- reward critic 与 cost critic 分离；
- PPO 策略损失使用 A_reward - lambda * A_cost；
- 拉格朗日乘子用 episode-level cost 进行 PID 更新。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium import spaces


def _build_mlp(input_dim: int, hidden_sizes: List[int], activation: type[nn.Module]) -> nn.Sequential:
    layers: List[nn.Module] = []
    last_dim = input_dim
    for hidden in hidden_sizes:
        layers.append(nn.Linear(last_dim, hidden))
        layers.append(activation())
        last_dim = hidden
    return nn.Sequential(*layers)


@dataclass
class TDCLPPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    cost_gamma: float = 0.99
    cost_gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    cost_vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lambda_init: float = 0.0
    lambda_max: float = 20.0
    pid_kp: float = 0.05
    pid_ki: float = 0.005
    pid_kd: float = 0.01
    hidden_sizes: Tuple[int, int] = (256, 256)


class TDCActorCritic(nn.Module):
    """共享特征层 + actor/reward critic/cost critic。"""

    def __init__(
        self,
        observation_space: spaces.Box,
        action_space: spaces.Box,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        obs_dim = int(np.prod(observation_space.shape))
        action_dim = int(np.prod(action_space.shape))
        self.features = _build_mlp(obs_dim, list(hidden_sizes), nn.Tanh)
        feat_dim = hidden_sizes[-1] if hidden_sizes else obs_dim
        self.actor_mean = nn.Linear(feat_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.reward_value = nn.Linear(feat_dim, 1)
        self.cost_value = nn.Linear(feat_dim, 1)

        self.register_buffer(
            'action_low',
            torch.as_tensor(action_space.low.reshape(1, -1), dtype=torch.float32),
        )
        self.register_buffer(
            'action_high',
            torch.as_tensor(action_space.high.reshape(1, -1), dtype=torch.float32),
        )
        self.register_buffer('action_scale', (self.action_high - self.action_low) / 2.0)
        self.register_buffer('action_center', (self.action_high + self.action_low) / 2.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(obs)
        return (
            self.actor_mean(features),
            self.reward_value(features).squeeze(-1),
            self.cost_value(features).squeeze(-1),
        )

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean, _, _ = self.forward(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def _squash_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        return self.action_center + self.action_scale * torch.tanh(raw_action)

    def _unsquash_action(self, action: torch.Tensor) -> torch.Tensor:
        normalized = (action - self.action_center) / torch.clamp(self.action_scale, min=1e-8)
        normalized = torch.clamp(normalized, -0.999999, 0.999999)
        return 0.5 * (torch.log1p(normalized) - torch.log1p(-normalized))

    def _squashed_log_prob(
        self,
        dist: torch.distributions.Normal,
        raw_action: torch.Tensor,
    ) -> torch.Tensor:
        tanh_raw = torch.tanh(raw_action)
        correction = torch.log(
            torch.clamp(self.action_scale * (1.0 - tanh_raw.pow(2)), min=1e-8)
        )
        return (dist.log_prob(raw_action) - correction).sum(dim=-1)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self.distribution(obs)
        raw_action = dist.mean if deterministic else dist.rsample()
        action = self._squash_action(raw_action)
        log_prob = self._squashed_log_prob(dist, raw_action)
        entropy = dist.entropy().sum(dim=-1)
        _, reward_value, cost_value = self.forward(obs)
        return action, log_prob, entropy, reward_value, cost_value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        dist = self.distribution(obs)
        raw_actions = self._unsquash_action(actions)
        log_prob = self._squashed_log_prob(dist, raw_actions)
        entropy = dist.entropy().sum(dim=-1)
        _, reward_value, cost_value = self.forward(obs)
        return log_prob, entropy, reward_value, cost_value


class TDCLPPO:
    """面向 gym_ocean SafeRLWrapper 的自研 PPO-Lagrangian。"""

    def __init__(
        self,
        policy: str,
        env: Any,
        cost_limit: float = 60.0,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        cost_gamma: float = 0.99,
        cost_gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        cost_vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        lambda_init: float = 0.0,
        lambda_max: float = 20.0,
        pid_kp: float = 0.05,
        pid_ki: float = 0.005,
        pid_kd: float = 0.01,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[str, torch.device] = "auto",
        **_: Any,
    ):
        if policy != 'MlpPolicy':
            raise ValueError("TDCLPPO 当前仅支持 MlpPolicy")
        self.env = env
        self.cost_limit = float(cost_limit)
        self.verbose = verbose
        self.tensorboard_log = tensorboard_log
        self.device = torch.device(
            'cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device)
        )
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        hidden_sizes = tuple((policy_kwargs or {}).get('net_arch', [256, 256]))
        self.config = TDCLPPOConfig(
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            cost_gamma=cost_gamma,
            cost_gae_lambda=cost_gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            cost_vf_coef=cost_vf_coef,
            max_grad_norm=max_grad_norm,
            lambda_init=lambda_init,
            lambda_max=lambda_max,
            pid_kp=pid_kp,
            pid_ki=pid_ki,
            pid_kd=pid_kd,
            hidden_sizes=hidden_sizes,
        )
        self.policy = TDCActorCritic(env.observation_space, env.action_space, hidden_sizes).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.lagrangian_multiplier = float(lambda_init)
        self._pid_integral = 0.0
        self._last_cost_error = 0.0
        self.num_timesteps = 0
        self.last_stats: Dict[str, float] = {}
        self._last_obs: Optional[np.ndarray] = None

    @property
    def n_envs(self) -> int:
        return int(getattr(self.env, 'num_envs', 1))

    def learn(self, total_timesteps: int, callback: Any = None, progress_bar: bool = False):
        if self._last_obs is None:
            self._last_obs = self._reset_env()
        while self.num_timesteps < total_timesteps:
            rollout = self._collect_rollout(callback)
            self._update_lagrangian(rollout['episode_costs'], rollout['costs'])
            losses = self._train_rollout(rollout)
            self.num_timesteps += rollout['n_steps'] * self.n_envs
            self.last_stats = {
                **losses,
                'lambda': float(self.lagrangian_multiplier),
                'episode_cost': float(np.mean(rollout['episode_costs'])) if rollout['episode_costs'] else 0.0,
                'avg_step_cost': float(np.mean(rollout['costs'])),
                'csr': float(1.0 - np.mean(np.asarray(rollout['costs']) > 0.0)),
            }
            if self.verbose > 0:
                print(
                    f"[TDCLPPO] steps={self.num_timesteps} "
                    f"lambda={self.last_stats['lambda']:.3f} "
                    f"ep_cost={self.last_stats['episode_cost']:.3f} "
                    f"csr={self.last_stats['csr']:.3f}"
                )
        return self

    def _reset_env(self) -> np.ndarray:
        obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        return np.asarray(obs, dtype=np.float32)

    def _step_env(self, actions: np.ndarray):
        result = self.env.step(actions)
        if len(result) == 4:
            obs, rewards, dones, infos = result
        else:
            obs, rewards, terminated, truncated, info = result
            done = bool(terminated or truncated)
            if done:
                reset_result = self.env.reset()
                obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            dones = np.asarray([done])
            infos = [info]
            rewards = np.asarray([rewards], dtype=np.float32)
            obs = np.asarray([obs], dtype=np.float32)
        return (
            np.asarray(obs, dtype=np.float32),
            np.asarray(rewards, dtype=np.float32).reshape(-1),
            np.asarray(dones, dtype=bool).reshape(-1),
            list(infos),
        )

    def _collect_rollout(self, callback: Any = None) -> Dict[str, Any]:
        obs_buf, action_buf, logprob_buf = [], [], []
        reward_buf, cost_buf, done_buf = [], [], []
        value_buf, cost_value_buf = [], []
        completed_episode_costs: List[float] = []
        running_episode_costs = np.zeros(self.n_envs, dtype=np.float32)

        obs = self._last_obs
        assert obs is not None
        for _ in range(self.config.n_steps):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                actions_t, log_probs_t, _, values_t, cost_values_t = self.policy.act(obs_tensor)
            actions = actions_t.cpu().numpy()
            next_obs, rewards, dones, infos = self._step_env(actions)
            costs = np.asarray([float(info.get('cost', 0.0)) for info in infos], dtype=np.float32)

            obs_buf.append(obs.copy())
            action_buf.append(actions.copy())
            logprob_buf.append(log_probs_t.cpu().numpy())
            reward_buf.append(rewards.copy())
            cost_buf.append(costs.copy())
            done_buf.append(dones.copy())
            value_buf.append(values_t.cpu().numpy())
            cost_value_buf.append(cost_values_t.cpu().numpy())

            running_episode_costs += costs
            for i, done in enumerate(dones):
                if done:
                    safe_ep = infos[i].get('safe_rl_episode', {})
                    completed_episode_costs.append(
                        float(safe_ep.get('episode_cost', running_episode_costs[i]))
                    )
                    running_episode_costs[i] = 0.0

            if callback is not None and hasattr(callback, 'on_step'):
                if callback.on_step() is False:
                    break
            obs = next_obs

        self._last_obs = obs
        with torch.no_grad():
            last_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            _, last_values_t, last_cost_values_t = self.policy.forward(last_obs_t)

        rewards_arr = np.asarray(reward_buf, dtype=np.float32)
        costs_arr = np.asarray(cost_buf, dtype=np.float32)
        dones_arr = np.asarray(done_buf, dtype=bool)
        values_arr = np.asarray(value_buf, dtype=np.float32)
        cost_values_arr = np.asarray(cost_value_buf, dtype=np.float32)

        returns, advantages = self._compute_gae(
            rewards_arr, values_arr, dones_arr, last_values_t.cpu().numpy(), self.config.gamma,
            self.config.gae_lambda,
        )
        cost_returns, cost_advantages = self._compute_gae(
            costs_arr, cost_values_arr, dones_arr, last_cost_values_t.cpu().numpy(),
            self.config.cost_gamma, self.config.cost_gae_lambda,
        )

        return {
            'obs': np.asarray(obs_buf, dtype=np.float32),
            'actions': np.asarray(action_buf, dtype=np.float32),
            'log_probs': np.asarray(logprob_buf, dtype=np.float32),
            'returns': returns,
            'advantages': advantages,
            'cost_returns': cost_returns,
            'cost_advantages': cost_advantages,
            'costs': costs_arr.reshape(-1),
            'episode_costs': completed_episode_costs,
            'n_steps': len(obs_buf),
        }

    def _compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_values: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
        for step in reversed(range(rewards.shape[0])):
            if step == rewards.shape[0] - 1:
                next_nonterminal = 1.0 - dones[step].astype(np.float32)
                next_values = last_values
            else:
                next_nonterminal = 1.0 - dones[step].astype(np.float32)
                next_values = values[step + 1]
            delta = rewards[step] + gamma * next_values * next_nonterminal - values[step]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[step] = last_gae
        returns = advantages + values
        return returns.astype(np.float32), advantages.astype(np.float32)

    def _update_lagrangian(self, episode_costs: List[float], step_costs: np.ndarray) -> None:
        observed_cost = float(np.mean(episode_costs)) if episode_costs else float(np.sum(step_costs) / self.n_envs)
        cost_error = observed_cost - self.cost_limit
        self._pid_integral += cost_error
        derivative = cost_error - self._last_cost_error
        delta = (
            self.config.pid_kp * cost_error
            + self.config.pid_ki * self._pid_integral
            + self.config.pid_kd * derivative
        )
        self._last_cost_error = cost_error
        self.lagrangian_multiplier = float(
            np.clip(self.lagrangian_multiplier + delta, 0.0, self.config.lambda_max)
        )

    def _train_rollout(self, rollout: Dict[str, Any]) -> Dict[str, float]:
        obs = rollout['obs'].reshape(-1, rollout['obs'].shape[-1])
        actions = rollout['actions'].reshape(-1, rollout['actions'].shape[-1])
        old_log_probs = rollout['log_probs'].reshape(-1)
        returns = rollout['returns'].reshape(-1)
        advantages = rollout['advantages'].reshape(-1)
        cost_returns = rollout['cost_returns'].reshape(-1)
        cost_advantages = rollout['cost_advantages'].reshape(-1)

        safe_advantages = advantages - self.lagrangian_multiplier * cost_advantages
        safe_advantages = (safe_advantages - safe_advantages.mean()) / (safe_advantages.std() + 1e-8)

        n_samples = obs.shape[0]
        indices = np.arange(n_samples)
        losses: Dict[str, float] = {}
        for _ in range(self.config.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n_samples, self.config.batch_size):
                mb_idx = indices[start:start + self.config.batch_size]
                obs_t = torch.as_tensor(obs[mb_idx], dtype=torch.float32, device=self.device)
                actions_t = torch.as_tensor(actions[mb_idx], dtype=torch.float32, device=self.device)
                old_log_probs_t = torch.as_tensor(old_log_probs[mb_idx], dtype=torch.float32, device=self.device)
                returns_t = torch.as_tensor(returns[mb_idx], dtype=torch.float32, device=self.device)
                cost_returns_t = torch.as_tensor(cost_returns[mb_idx], dtype=torch.float32, device=self.device)
                adv_t = torch.as_tensor(safe_advantages[mb_idx], dtype=torch.float32, device=self.device)

                log_probs, entropy, values, cost_values = self.policy.evaluate_actions(obs_t, actions_t)
                ratio = torch.exp(log_probs - old_log_probs_t)
                policy_loss_1 = adv_t * ratio
                policy_loss_2 = adv_t * torch.clamp(
                    ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range
                )
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                value_loss = nn.functional.mse_loss(values, returns_t)
                cost_value_loss = nn.functional.mse_loss(cost_values, cost_returns_t)
                entropy_loss = -entropy.mean()
                loss = (
                    policy_loss
                    + self.config.vf_coef * value_loss
                    + self.config.cost_vf_coef * cost_value_loss
                    + self.config.ent_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                losses = {
                    'policy_loss': float(policy_loss.detach().cpu()),
                    'value_loss': float(value_loss.detach().cpu()),
                    'cost_value_loss': float(cost_value_loss.detach().cpu()),
                    'entropy': float(entropy.mean().detach().cpu()),
                }
        return losses

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        obs_arr = np.asarray(obs, dtype=np.float32)
        single = obs_arr.ndim == 1
        if single:
            obs_arr = obs_arr[None, :]
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
            actions, _, _, _, _ = self.policy.act(obs_t, deterministic=deterministic)
        actions_np = actions.cpu().numpy()
        return (actions_np[0] if single else actions_np), None

    def warm_start_from_sb3(self, model_path: str) -> bool:
        """尝试从 SB3 PPO 迁移 actor；结构不匹配则安全跳过。"""
        try:
            from stable_baselines3 import PPO

            sb3_model = PPO.load(model_path, device=self.device)
            src_state = sb3_model.policy.state_dict()
            dst_state = self.policy.state_dict()
            copied = 0
            for key, value in src_state.items():
                if key in dst_state and dst_state[key].shape == value.shape:
                    dst_state[key] = value
                    copied += 1
            if copied:
                self.policy.load_state_dict(dst_state)
            if self.verbose > 0:
                print(f"TDCLPPO warm-start copied {copied} tensors from {model_path}")
            return copied > 0
        except Exception as exc:
            if self.verbose > 0:
                print(f"TDCLPPO warm-start skipped: {exc}")
            return False

    def save(self, path: Union[str, os.PathLike], *args, **kwargs) -> None:
        save_path = self._normalize_model_path(path)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'policy_state': self.policy.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'config': asdict(self.config),
            'cost_limit': self.cost_limit,
            'lagrangian_multiplier': self.lagrangian_multiplier,
            'pid_integral': self._pid_integral,
            'last_cost_error': self._last_cost_error,
            'num_timesteps': self.num_timesteps,
        }, save_path)

    @classmethod
    def load(
        cls,
        path: Union[str, os.PathLike],
        env: Optional[Any] = None,
        device: Union[str, torch.device] = "auto",
        **kwargs: Any,
    ) -> 'TDCLPPO':
        load_path = cls._normalize_model_path(path)
        data = torch.load(load_path, map_location=device if device != 'auto' else 'cpu')
        if env is None:
            raise ValueError("TDCLPPO.load 需要传入 env")
        config = dict(data['config'])
        hidden_sizes = config.pop('hidden_sizes', None)
        if hidden_sizes is not None and 'policy_kwargs' not in kwargs:
            config['policy_kwargs'] = {'net_arch': list(hidden_sizes)}
        config.update(kwargs)
        model = cls(
            'MlpPolicy',
            env,
            cost_limit=data.get('cost_limit', 60.0),
            device=device,
            **config,
        )
        model.policy.load_state_dict(data['policy_state'])
        model.optimizer.load_state_dict(data['optimizer_state'])
        model.lagrangian_multiplier = float(data.get('lagrangian_multiplier', 0.0))
        model._pid_integral = float(data.get('pid_integral', 0.0))
        model._last_cost_error = float(data.get('last_cost_error', 0.0))
        model.num_timesteps = int(data.get('num_timesteps', 0))
        return model

    @staticmethod
    def _normalize_model_path(path: Union[str, os.PathLike]) -> str:
        path_str = str(path)
        return path_str if path_str.endswith('.zip') else f"{path_str}.zip"


__all__ = ['TDCLPPO', 'TDCLPPOConfig']

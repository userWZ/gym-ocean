"""Constraint-Aware Multi-Task Safe PPO.

This is the in-repo Safe-RL method used for the CA-MT-SafePPO experiments. It
keeps the PPO update path from Stable-Baselines3, but changes rollout collection
to consume Gym-Ocean's unified ``info["cost_terms"]`` contract:

    adjusted_reward = reward - sum(lambda_i * priority_i * normalized_cost_i)

The multipliers are updated per constraint with PID-Lagrangian control and
anti-windup clipping. The same class can be reused across tasks because
constraint names, limits and priorities come from the environment config.
"""

from __future__ import annotations

import os
import pickle
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Type, Union

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.vec_env import VecEnv

from .lagrangian_ppo import LagrangianPPO, SafeRolloutBuffer


class MultiCostRolloutBuffer(SafeRolloutBuffer):
    """Rollout buffer that stores a vector of normalized constraint costs."""

    def __init__(
        self,
        *args,
        constraint_names: Optional[Iterable[str]] = None,
        **kwargs,
    ):
        self.constraint_names = list(constraint_names or [])
        self.n_constraints = len(self.constraint_names)
        self.multi_costs = None
        self.multi_cost_returns = None
        self.multi_cost_advantages = None
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        shape = (self.buffer_size, self.n_envs, self.n_constraints)
        self.multi_costs = np.zeros(shape, dtype=np.float32)
        self.multi_cost_returns = np.zeros(shape, dtype=np.float32)
        self.multi_cost_advantages = np.zeros(shape, dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor,
        cost: Optional[np.ndarray] = None,
        cost_vector: Optional[np.ndarray] = None,
    ) -> None:
        super().add(obs, action, reward, episode_start, value, log_prob, cost=cost)
        if cost_vector is not None and self.n_constraints > 0:
            index = (self.pos - 1) % self.buffer_size
            self.multi_costs[index] = np.asarray(cost_vector, dtype=np.float32)

    def compute_returns_and_advantage(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        last_cost_value: Optional[torch.Tensor] = None,
    ) -> None:
        super().compute_returns_and_advantage(last_values, dones, last_cost_value)
        if self.n_constraints == 0:
            return

        next_cost_return = np.zeros((self.n_envs, self.n_constraints), dtype=np.float32)
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = (1.0 - dones).reshape(self.n_envs, 1)
            else:
                next_non_terminal = (1.0 - self.episode_starts[step + 1]).reshape(self.n_envs, 1)
                next_cost_return = self.multi_cost_returns[step + 1]
            self.multi_cost_returns[step] = (
                self.multi_costs[step]
                + self.cost_gamma * next_non_terminal * next_cost_return
            )
        self.multi_cost_advantages = self.multi_cost_returns.copy()


class CAMTSafePPO(LagrangianPPO):
    """Constraint-Aware Multi-Task Safe PPO with vector PID multipliers."""

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        *,
        constraint_names: Optional[Iterable[str]] = None,
        constraint_limits: Optional[Mapping[str, float]] = None,
        constraint_priorities: Optional[Mapping[str, float]] = None,
        anti_windup_limit: float = 25.0,
        pid_update: bool = True,
        cost_limit: float = 0.05,
        lagrangian_lr: float = 0.01,
        lagrangian_init: float = 0.0,
        lagrangian_max: float = 10.0,
        cost_gamma: float = 0.99,
        lagrangian_update_mode: str = 'pid',
        pid_kp: float = 1.0,
        pid_ki: float = 0.1,
        pid_kd: float = 0.0,
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        target_kl: Optional[float] = None,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[torch.device, str] = "auto",
        _init_setup_model: bool = True,
    ):
        inferred_names = list(constraint_names or self._infer_constraint_names(env))
        if not inferred_names:
            inferred_names = ['collision', 'velocity', 'attitude']
        self.constraint_names = inferred_names
        self.constraint_limits = {
            name: float((constraint_limits or {}).get(name, cost_limit))
            for name in self.constraint_names
        }
        self.constraint_priorities = {
            name: float((constraint_priorities or {}).get(name, 1.0))
            for name in self.constraint_names
        }
        self.anti_windup_limit = anti_windup_limit
        self.pid_update = pid_update
        self.lagrangian_multipliers = {
            name: float(lagrangian_init) for name in self.constraint_names
        }
        self._pid_integral = {name: 0.0 for name in self.constraint_names}
        self._pid_last_error = {name: 0.0 for name in self.constraint_names}
        self._batch_constraint_costs: Dict[str, List[float]] = defaultdict(list)
        self._avg_constraint_costs = {name: 0.0 for name in self.constraint_names}
        self._lambda_stability = 0.0

        super().__init__(
            policy=policy,
            env=env,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_init=lagrangian_init,
            lagrangian_max=lagrangian_max,
            cost_gamma=cost_gamma,
            lagrangian_update_mode=lagrangian_update_mode,
            pid_kp=pid_kp,
            pid_ki=pid_ki,
            pid_kd=pid_kd,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            clip_range_vf=clip_range_vf,
            normalize_advantage=normalize_advantage,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            target_kl=target_kl,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
        )

    def _setup_model(self) -> None:
        super()._setup_model()
        self.rollout_buffer = MultiCostRolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            cost_gamma=self.cost_gamma,
            constraint_names=self.constraint_names,
        )

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: MultiCostRolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        assert self._last_obs is not None, "No previous observation"

        self.policy.set_training_mode(False)
        n_steps = 0
        rollout_buffer.reset()
        self._batch_costs = []
        self._batch_constraint_costs = defaultdict(list)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(self._last_obs).to(self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()

            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)
            cost_vectors = self._extract_cost_vectors(infos)
            scalar_costs = np.asarray([
                self._extract_cost_terms(info).get('total', float(np.sum(cost_vectors[i])))
                for i, info in enumerate(infos)
            ], dtype=np.float32)
            penalties = self._constraint_penalties(cost_vectors)

            self._batch_costs.extend(scalar_costs.tolist())
            for idx, name in enumerate(self.constraint_names):
                self._batch_constraint_costs[name].extend(cost_vectors[:, idx].tolist())
            self._refresh_limits_and_priorities(infos)

            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if callback.on_step() is False:
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(
                        infos[idx]["terminal_observation"]
                    )[0]
                    with torch.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value.cpu().numpy()

            adjusted_rewards = rewards - penalties
            rollout_buffer.add(
                self._last_obs,
                actions,
                adjusted_rewards,
                self._last_episode_starts,
                values,
                log_probs,
                cost=scalar_costs,
                cost_vector=cost_vectors,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        with torch.no_grad():
            values = self.policy.predict_values(torch.as_tensor(new_obs).to(self.device))

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        if self._batch_costs:
            self._avg_cost = float(np.mean(self._batch_costs))
        for name in self.constraint_names:
            values = self._batch_constraint_costs.get(name, [])
            self._avg_constraint_costs[name] = float(np.mean(values)) if values else 0.0

        lambda_before = dict(self.lagrangian_multipliers)
        self._update_vector_lagrangian_multipliers()
        self._lambda_stability = float(np.mean([
            abs(self.lagrangian_multipliers[name] - lambda_before[name])
            for name in self.constraint_names
        ])) if self.constraint_names else 0.0
        self._lagrangian_multiplier = float(sum(self.lagrangian_multipliers.values()))

        PPO.train(self)

        if self.logger is not None:
            self.logger.record("safe_rl/avg_cost", self._avg_cost)
            self.logger.record("safe_rl/lambda_sum", self._lagrangian_multiplier)
            self.logger.record("safe_rl/lambda_stability", self._lambda_stability)
            for name in self.constraint_names:
                self.logger.record(f"safe_rl/constraint_cost/{name}", self._avg_constraint_costs[name])
                self.logger.record(f"safe_rl/lambda/{name}", self.lagrangian_multipliers[name])
                self.logger.record(f"safe_rl/limit/{name}", self.constraint_limits[name])
                self.logger.record(f"safe_rl/priority/{name}", self.constraint_priorities[name])

    def get_safe_rl_stats(self) -> Dict[str, Any]:
        return {
            'algorithm': 'CA-MT-SafePPO',
            'lagrangian_multipliers': dict(self.lagrangian_multipliers),
            'avg_cost': self._avg_cost,
            'avg_constraint_costs': dict(self._avg_constraint_costs),
            'constraint_limits': dict(self.constraint_limits),
            'constraint_priorities': dict(self.constraint_priorities),
            'lambda_stability': self._lambda_stability,
            'constraint_satisfied': all(
                self._avg_constraint_costs[name] <= self.constraint_limits[name]
                for name in self.constraint_names
            ),
        }

    def save(self, path: str, *args, **kwargs) -> None:
        super().save(path, *args, **kwargs)
        extra_data = {
            'constraint_names': self.constraint_names,
            'constraint_limits': self.constraint_limits,
            'constraint_priorities': self.constraint_priorities,
            'lagrangian_multipliers': self.lagrangian_multipliers,
            'pid_integral': self._pid_integral,
            'pid_last_error': self._pid_last_error,
            'avg_constraint_costs': self._avg_constraint_costs,
        }
        with open(path.replace('.zip', '_ca_mt_safe_ppo.pkl'), 'wb') as f:
            pickle.dump(extra_data, f)

    @classmethod
    def load(
        cls,
        path: str,
        env: Optional[GymEnv] = None,
        device: Union[torch.device, str] = "auto",
        **kwargs,
    ) -> "CAMTSafePPO":
        extra_path = path.replace('.zip', '_ca_mt_safe_ppo.pkl')
        extra_data: Dict[str, Any] = {}
        if os.path.exists(extra_path):
            with open(extra_path, 'rb') as f:
                extra_data = pickle.load(f)
        kwargs.setdefault('constraint_names', extra_data.get('constraint_names'))
        kwargs.setdefault('constraint_limits', extra_data.get('constraint_limits'))
        kwargs.setdefault('constraint_priorities', extra_data.get('constraint_priorities'))
        model = super().load(path, env=env, device=device, **kwargs)
        if extra_data:
            model.constraint_names = extra_data.get('constraint_names', model.constraint_names)
            model.constraint_limits = extra_data.get('constraint_limits', model.constraint_limits)
            model.constraint_priorities = extra_data.get('constraint_priorities', model.constraint_priorities)
            model.lagrangian_multipliers = extra_data.get(
                'lagrangian_multipliers', model.lagrangian_multipliers)
            model._pid_integral = extra_data.get('pid_integral', model._pid_integral)
            model._pid_last_error = extra_data.get('pid_last_error', model._pid_last_error)
            model._avg_constraint_costs = extra_data.get(
                'avg_constraint_costs', model._avg_constraint_costs)
        return model

    def _constraint_penalties(self, cost_vectors: np.ndarray) -> np.ndarray:
        multipliers = np.asarray([
            self.lagrangian_multipliers[name] * self.constraint_priorities[name]
            for name in self.constraint_names
        ], dtype=np.float32)
        if multipliers.size == 0:
            return np.zeros(cost_vectors.shape[0], dtype=np.float32)
        return cost_vectors @ multipliers

    def _update_vector_lagrangian_multipliers(self) -> None:
        for name in self.constraint_names:
            error = self._avg_constraint_costs[name] - self.constraint_limits[name]
            previous_lambda = self.lagrangian_multipliers[name]
            saturated_low = previous_lambda <= 0.0 and error < 0.0
            saturated_high = previous_lambda >= self.lagrangian_max and error > 0.0
            if not (saturated_low or saturated_high):
                self._pid_integral[name] = float(np.clip(
                    self._pid_integral[name] + error,
                    -self.anti_windup_limit,
                    self.anti_windup_limit,
                ))
            derivative = error - self._pid_last_error[name]
            self._pid_last_error[name] = error

            if self.pid_update or self.lagrangian_update_mode == 'pid':
                control = (
                    self.pid_kp * error
                    + self.pid_ki * self._pid_integral[name]
                    + self.pid_kd * derivative
                )
                delta = self.lagrangian_lr * control
            else:
                delta = self.lagrangian_lr * error

            self.lagrangian_multipliers[name] = float(np.clip(
                previous_lambda + delta,
                0.0,
                self.lagrangian_max,
            ))

    def _extract_cost_vectors(self, infos: List[Dict[str, Any]]) -> np.ndarray:
        rows = []
        for info in infos:
            terms = self._extract_cost_terms(info)
            components = terms.get('normalized_components') or terms.get('components') or {}
            rows.append([
                float(terms.get('total', 0.0) or 0.0)
                if name == 'total_cost'
                else
                float(components.get(name, 0.0) or 0.0)
                for name in self.constraint_names
            ])
        return np.asarray(rows, dtype=np.float32)

    @staticmethod
    def _extract_cost_terms(info: Mapping[str, Any]) -> Dict[str, Any]:
        terms = info.get('cost_terms')
        if isinstance(terms, Mapping):
            return dict(terms)
        costs = info.get('costs')
        if isinstance(costs, Mapping):
            return {
                'components': dict(costs),
                'normalized_components': dict(costs),
                'total': float(info.get('cost', sum(costs.values()))),
                'limits': {},
                'priorities': {},
            }
        return {
            'components': {'cost': float(info.get('cost', 0.0))},
            'normalized_components': {'cost': float(info.get('cost', 0.0))},
            'total': float(info.get('cost', 0.0)),
            'limits': {},
            'priorities': {},
        }

    def _refresh_limits_and_priorities(self, infos: List[Dict[str, Any]]) -> None:
        for info in infos:
            terms = self._extract_cost_terms(info)
            for name, value in (terms.get('limits') or {}).items():
                if name in self.constraint_limits:
                    self.constraint_limits[name] = float(value)
            for name, value in (terms.get('priorities') or {}).items():
                if name in self.constraint_priorities:
                    self.constraint_priorities[name] = float(value)

    @staticmethod
    def _infer_constraint_names(env: Union[GymEnv, str]) -> List[str]:
        if isinstance(env, str):
            return []
        candidates: List[Any] = []
        if hasattr(env, 'envs') and getattr(env, 'envs'):
            candidates.extend(getattr(env, 'envs'))
        candidates.append(env)

        for candidate in candidates:
            unwrapped = candidate.unwrapped if hasattr(candidate, 'unwrapped') else candidate
            env_config = getattr(unwrapped, 'env_config', None)
            constraints = getattr(env_config, 'constraints', None)
            enabled = getattr(constraints, 'enabled', None)
            if enabled:
                return list(enabled)
        return []


__all__ = ['CAMTSafePPO', 'MultiCostRolloutBuffer']

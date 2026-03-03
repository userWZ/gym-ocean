"""
Lagrangian PPO for Constrained Reinforcement Learning.

基于拉格朗日乘数法的 PPO 算法实现，用于处理受约束的强化学习问题 (CMDP)。

核心思想：
    将受约束优化问题转化为无约束的拉格朗日对偶问题：
    
    原问题：
        max J(π) = E[Σγ^t r_t]
        s.t. C(π) = E[Σγ^t c_t] ≤ d
    
    拉格朗日形式：
        max_π min_λ≥0 L(π, λ) = J(π) - λ * (C(π) - d)
    
    交替优化：
        1. 固定 λ, 使用 PPO 更新策略 π（reward = r - λ * c）
        2. 固定 π, 更新 λ = max(0, λ + lr_λ * (C(π) - d))

参考文献：
- Tessler et al. (2019) "Reward Constrained Policy Optimization"
- Ray et al. (2019) "Benchmarking Safe Exploration in Deep RL"
- Stooke et al. (2020) "Responsive Safety in Reinforcement Learning"

Author: Wang Zihao
Date: 2026-01-04
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type, Union

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.vec_env import VecEnv


class SafeRolloutBuffer(RolloutBuffer):
    """
    扩展 RolloutBuffer 以存储约束成本。
    
    在标准 PPO rollout buffer 基础上添加：
    - costs: 每步的约束成本
    - cost_returns: 成本回报（用于值函数估计）
    - cost_advantages: 成本优势（用于策略更新）
    """
    
    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: Union[torch.device, str] = "auto",
        gae_lambda: float = 1,
        gamma: float = 0.99,
        n_envs: int = 1,
        cost_gamma: float = 0.99,  # 成本折扣因子
    ):
        super().__init__(
            buffer_size, observation_space, action_space, device, gae_lambda, gamma, n_envs
        )
        self.cost_gamma = cost_gamma
        self.costs = None
        self.cost_returns = None
        self.cost_advantages = None
    
    def reset(self) -> None:
        """重置缓冲区。"""
        super().reset()
        # 初始化成本相关数组
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
    
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor,
        cost: Optional[np.ndarray] = None,
    ) -> None:
        """
        添加一步数据到缓冲区。
        
        Args:
            obs: 观测
            action: 动作
            reward: 奖励
            episode_start: episode 开始标志
            value: 状态价值
            log_prob: 动作对数概率
            cost: 约束成本（新增）
        """
        # 调用父类方法添加标准数据
        super().add(obs, action, reward, episode_start, value, log_prob)
        
        # 存储成本（在父类的 pos 更新前保存）
        if cost is not None:
            self.costs[self.pos - 1] = cost.copy() if self.pos > 0 else cost.copy()
    
    def compute_returns_and_advantage(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        last_cost_value: Optional[torch.Tensor] = None,
    ) -> None:
        """
        计算回报和优势，包括成本回报。
        
        Args:
            last_values: 最后状态的价值估计
            dones: 结束标志
            last_cost_value: 最后状态的成本价值估计（可选）
        """
        # 调用父类计算标准回报和优势
        super().compute_returns_and_advantage(last_values, dones)
        
        # 计算成本回报（简单的折扣累积）
        if self.costs is not None:
            last_cost = 0 if last_cost_value is None else last_cost_value.cpu().numpy().flatten()
            
            for step in reversed(range(self.buffer_size)):
                if step == self.buffer_size - 1:
                    next_non_terminal = 1.0 - dones
                    next_cost_return = last_cost
                else:
                    next_non_terminal = 1.0 - self.episode_starts[step + 1]
                    next_cost_return = self.cost_returns[step + 1]
                
                self.cost_returns[step] = (
                    self.costs[step] + self.cost_gamma * next_non_terminal * next_cost_return
                )
            
            # 成本优势 = 成本回报 - 平均成本（简化版本）
            self.cost_advantages = self.cost_returns.copy()
    
    def get(self, batch_size: Optional[int] = None):
        """
        生成批次数据的生成器。
        
        扩展父类实现，添加成本数据。
        """
        for batch in super().get(batch_size):
            # 注意：父类返回的是 RolloutBufferSamples
            # 我们需要扩展它以包含成本信息
            yield batch


class LagrangianPPO(PPO):
    """
    Lagrangian PPO for Constrained RL.
    
    使用拉格朗日乘数法处理约束的 PPO 算法。
    
    核心修改：
    1. 使用 SafeRolloutBuffer 存储成本
    2. 维护并更新拉格朗日乘数 λ
    3. 在策略更新时使用调整后的奖励: r_adj = r - λ * c
    
    Args:
        policy: 策略网络
        env: 环境
        cost_limit: 约束限制 d（允许的平均成本上限）
        lagrangian_lr: 拉格朗日乘数学习率
        lagrangian_init: 拉格朗日乘数初始值
        cost_gamma: 成本折扣因子
        **kwargs: PPO 的其他参数
    
    Example:
        >>> from safe_rl.algorithms import LagrangianPPO
        >>> from gym_ocean.envs.terrain_following import SafeTerrainFollowingEnv
        >>> 
        >>> env = SafeTerrainFollowingEnv(...)
        >>> model = LagrangianPPO(
        ...     'MlpPolicy', env,
        ...     cost_limit=0.05,
        ...     lagrangian_lr=0.01,
        ...     verbose=1
        ... )
        >>> model.learn(total_timesteps=100000)
    """
    
    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        # Lagrangian 特定参数
        cost_limit: float = 0.05,
        lagrangian_lr: float = 0.01,
        lagrangian_init: float = 0.0,
        lagrangian_max: float = 10.0,
        cost_gamma: float = 0.99,
        # 约束更新策略
        lagrangian_update_mode: str = 'batch',  # 'batch' or 'step'
        pid_kp: float = 1.0,  # PID 控制器参数（可选的高级模式）
        pid_ki: float = 0.1,
        pid_kd: float = 0.0,
        # PPO 标准参数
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
        # 存储 Lagrangian 参数（在父类初始化前）
        self.cost_limit = cost_limit
        self.lagrangian_lr = lagrangian_lr
        self.lagrangian_init = lagrangian_init
        self.lagrangian_max = lagrangian_max
        self.cost_gamma = cost_gamma
        self.lagrangian_update_mode = lagrangian_update_mode
        
        # PID 控制器参数
        self.pid_kp = pid_kp
        self.pid_ki = pid_ki
        self.pid_kd = pid_kd
        
        # 初始化 Lagrangian 乘数
        self._lagrangian_multiplier = lagrangian_init
        
        # 统计信息
        self._episode_costs: List[float] = []
        self._batch_costs: List[float] = []
        self._avg_cost = 0.0
        self._cost_integral = 0.0  # PID 积分项
        self._last_cost_error = 0.0  # PID 微分项
        
        # 调用父类初始化
        super().__init__(
            policy=policy,
            env=env,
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
            _init_setup_model=False,  # 延迟模型设置
        )
        
        # 现在设置模型（使用自定义的 SafeRolloutBuffer）
        if _init_setup_model:
            self._setup_model()
    
    def _setup_model(self) -> None:
        """设置模型，使用 SafeRolloutBuffer。"""
        # 先调用父类设置
        super()._setup_model()
        
        # 替换 rollout buffer 为 SafeRolloutBuffer
        self.rollout_buffer = SafeRolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            cost_gamma=self.cost_gamma,
        )
    
    @property
    def lagrangian_multiplier(self) -> float:
        """获取当前拉格朗日乘数。"""
        return self._lagrangian_multiplier
    
    @lagrangian_multiplier.setter
    def lagrangian_multiplier(self, value: float) -> None:
        """设置拉格朗日乘数（钳制到非负）。"""
        self._lagrangian_multiplier = max(0.0, min(value, self.lagrangian_max))
    
    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        收集 rollouts，包括约束成本。
        
        扩展父类实现，从 info 中提取成本信息。
        """
        assert self._last_obs is not None, "No previous observation"
        
        # 切换到评估模式
        self.policy.set_training_mode(False)
        
        n_steps = 0
        rollout_buffer.reset()
        
        # 重置成本收集
        self._batch_costs = []
        
        callback.on_rollout_start()
        
        while n_steps < n_rollout_steps:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(self._last_obs).to(self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()
            
            # 裁剪动作
            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(
                    actions, self.action_space.low, self.action_space.high
                )
            
            # 执行动作
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            
            # 从 info 中提取成本
            costs = np.array([
                info.get('cost', 0.0) for info in infos
            ], dtype=np.float32)
            
            self._batch_costs.extend(costs.tolist())
            
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            
            if callback.on_step() is False:
                return False
            
            self._update_info_buffer(infos, dones)
            n_steps += 1
            
            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)
            
            # 处理超时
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
            
            # === 关键修改：调整奖励 ===
            # r_adjusted = r - λ * c
            adjusted_rewards = rewards - self._lagrangian_multiplier * costs
            
            # 添加到 buffer（使用调整后的奖励）
            rollout_buffer.add(
                self._last_obs,
                actions,
                adjusted_rewards,  # 使用调整后的奖励
                self._last_episode_starts,
                values,
                log_probs,
                cost=costs,  # 同时存储原始成本
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
        
        with torch.no_grad():
            values = self.policy.predict_values(
                torch.as_tensor(new_obs).to(self.device)
            )
        
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        
        callback.on_rollout_end()
        
        return True
    
    def train(self) -> None:
        """
        训练策略，包括拉格朗日乘数更新。
        
        扩展父类实现，在 PPO 更新后更新拉格朗日乘数。
        """
        # 计算当前 batch 的平均成本
        if len(self._batch_costs) > 0:
            self._avg_cost = np.mean(self._batch_costs)
        
        # 更新拉格朗日乘数
        self._update_lagrangian_multiplier()
        
        # 记录更新前的 lambda
        lambda_before = self._lagrangian_multiplier
        
        # 调用父类的 PPO 训练
        super().train()
        
        # 记录到 tensorboard
        if self.logger is not None:
            self.logger.record("safe_rl/lagrangian_multiplier", self._lagrangian_multiplier)
            self.logger.record("safe_rl/avg_cost", self._avg_cost)
            self.logger.record("safe_rl/cost_limit", self.cost_limit)
            self.logger.record("safe_rl/cost_violation", self._avg_cost - self.cost_limit)
            self.logger.record("safe_rl/constraint_satisfied", int(self._avg_cost <= self.cost_limit))
    
    def _update_lagrangian_multiplier(self) -> None:
        """
        更新拉格朗日乘数。
        
        使用 PID 控制器或简单的梯度上升。
        """
        # 约束违反量
        cost_error = self._avg_cost - self.cost_limit
        
        if self.lagrangian_update_mode == 'pid':
            # PID 控制器
            self._cost_integral += cost_error
            cost_derivative = cost_error - self._last_cost_error
            
            delta_lambda = (
                self.pid_kp * cost_error +
                self.pid_ki * self._cost_integral +
                self.pid_kd * cost_derivative
            )
            
            self._last_cost_error = cost_error
        else:
            # 简单梯度上升
            delta_lambda = self.lagrangian_lr * cost_error
        
        # 更新乘数（非负约束）
        self.lagrangian_multiplier = self._lagrangian_multiplier + delta_lambda
    
    def get_safe_rl_stats(self) -> Dict[str, Any]:
        """获取 Safe RL 相关统计信息。"""
        return {
            'lagrangian_multiplier': self._lagrangian_multiplier,
            'avg_cost': self._avg_cost,
            'cost_limit': self.cost_limit,
            'cost_violation': self._avg_cost - self.cost_limit,
            'constraint_satisfied': self._avg_cost <= self.cost_limit,
        }
    
    def save(self, path: str, *args, **kwargs) -> None:
        """
        保存模型，包括拉格朗日相关参数。
        """
        # 保存额外参数
        extra_data = {
            'lagrangian_multiplier': self._lagrangian_multiplier,
            'cost_limit': self.cost_limit,
            'lagrangian_lr': self.lagrangian_lr,
            'lagrangian_max': self.lagrangian_max,
            'avg_cost': self._avg_cost,
        }
        
        # 更新 kwargs
        if 'exclude' not in kwargs:
            kwargs['exclude'] = []
        
        super().save(path, *args, **kwargs)
        
        # 单独保存 Lagrangian 参数
        import pickle
        base_path = path[:-4] if path.endswith('.zip') else path
        lagrangian_path = base_path + '_lagrangian.pkl'
        with open(lagrangian_path, 'wb') as f:
            pickle.dump(extra_data, f)
    
    @classmethod
    def load(
        cls,
        path: str,
        env: Optional[GymEnv] = None,
        device: Union[torch.device, str] = "auto",
        **kwargs,
    ) -> "LagrangianPPO":
        """
        加载模型，包括拉格朗日相关参数。
        """
        # 加载 Lagrangian 参数
        import os
        import pickle
        
        lagrangian_path = path.replace('.zip', '_lagrangian.pkl')
        if os.path.exists(lagrangian_path):
            with open(lagrangian_path, 'rb') as f:
                extra_data = pickle.load(f)
        else:
            extra_data = {}
        
        # 仅在 kwargs 中未提供时使用 extra_data/默认值（避免覆盖用户传入值）
        lag_cost_limit = kwargs.pop('cost_limit', extra_data.get('cost_limit', 25.0))
        lag_lr = kwargs.pop('lagrangian_lr', extra_data.get('lagrangian_lr', 0.005))
        lag_init = kwargs.pop('lagrangian_init', extra_data.get('lagrangian_multiplier', 0.1))
        lag_max = kwargs.pop('lagrangian_max', extra_data.get('lagrangian_max', 10.0))
        
        # 调用父类加载（不传 lagrangian 相关参数，避免 PPO 不认识这些参数）
        model = super().load(path, env=env, device=device, **kwargs)
        
        # 手动设置 Lagrangian 参数（因为 SB3 load 不会传自定义参数到构造函数）
        model.cost_limit = lag_cost_limit
        model.lagrangian_lr = lag_lr
        model.lagrangian_max = lag_max
        model._lagrangian_multiplier = lag_init
        
        # 从 extra_data 恢复运行时状态
        if 'lagrangian_multiplier' in extra_data:
            model._lagrangian_multiplier = extra_data['lagrangian_multiplier']
        if 'avg_cost' in extra_data:
            model._avg_cost = extra_data['avg_cost']
        
        return model

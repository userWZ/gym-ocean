"""
Terrain-Predictive Safe Policy Optimization (TP-SPO).

一种面向 AUV 地形跟踪的安全强化学习算法，核心创新：

1. **前瞻性代价函数 (Predictive Cost)**:
   利用观测中的 10 维前视地形剖面，估算未来 K 步的碰撞风险。
   代价不仅反映当前安全违反，更预测即将到来的危险。

2. **双头价值网络 (Dual-Critic)**:
   共享特征提取器 + 独立的奖励价值头 V_r(s) 和安全代价价值头 V_c(s)。
   安全 Critic 提供更精确的代价优势估计。

3. **自适应拉格朗日更新 (Predictive Lagrangian)**:
   λ 的更新不仅基于当前代价违反，还结合安全 Critic 的预测：
       λ_{t+1} = max(0, λ_t + lr_λ * (J_c + β * V̄_c - d))
   使得 λ 能主动对高风险区域做出预防性响应。

4. **地形复杂度自适应安全裕度 (Adaptive Safety Margin)**:
   安全距离阈值根据地形梯度动态调整：
       d_eff = d_base * (1 + α * |∇terrain|)
   在崎岖地形中自动要求更大安全裕度。

与标准 Lagrangian PPO 的关键区别：
- 标准方法: 代价仅基于当前状态 → λ 始终为 0 (代价太小)
- TP-SPO:   代价包含前瞻预测 → λ 主动调节 → 真正的安全约束机制

参考文献：
- Tessler et al. (2019) "Reward Constrained Policy Optimization"
- Chow et al. (2018) "Risk-Constrained RL with CVaR"
- 本工作原创：地形感知前瞻约束机制

Author: Wang Zihao
Date: 2026-02-27
"""

from __future__ import annotations

import pickle
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, Schedule
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecEnv


# ============================================================================
# 双头策略网络
# ============================================================================

class DualCriticNetwork(nn.Module):
    """
    双头 Critic 网络：共享特征提取 + 奖励/代价独立头。

    结构:
        obs → SharedMLP → feature
                          ├→ RewardHead → V_r(s)
                          └→ CostHead   → V_c(s)

    安全 Critic V_c(s) 的作用:
    - 估计从当前状态开始的累积代价期望
    - 为自适应拉格朗日更新提供前瞻性代价信号
    - 提高代价优势 (cost advantage) 估计精度
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.cost_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """预测代价价值 V_c(s)。"""
        return self.cost_head(features)


# ============================================================================
# 安全 Rollout Buffer (含代价价值估计)
# ============================================================================

class TPSPORolloutBuffer(RolloutBuffer):
    """
    TP-SPO 专用 Rollout Buffer。

    在标准 RolloutBuffer 基础上添加:
    - costs:           每步的即时代价 c_t
    - cost_values:     安全 Critic 的估计 V_c(s_t)
    - cost_returns:    代价回报 (TD(λ) 估计)
    - cost_advantages: 代价优势 A_c(s_t, a_t)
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
        cost_gamma: float = 0.995,
        cost_gae_lambda: float = 0.97,
    ):
        super().__init__(
            buffer_size, observation_space, action_space, device, gae_lambda, gamma, n_envs
        )
        self.cost_gamma = cost_gamma
        self.cost_gae_lambda = cost_gae_lambda
        self.costs = None
        self.cost_values = None
        self.cost_returns = None
        self.cost_advantages = None

    def reset(self) -> None:
        super().reset()
        self.costs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.cost_values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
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
        cost_value: Optional[torch.Tensor] = None,
    ) -> None:
        """添加一步数据，包含代价及安全 Critic 估计。"""
        if cost is not None:
            self.costs[self.pos] = cost.copy()
        if cost_value is not None:
            self.cost_values[self.pos] = cost_value.cpu().numpy().flatten()

        super().add(obs, action, reward, episode_start, value, log_prob)

    def compute_returns_and_advantage(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
        last_cost_values: Optional[torch.Tensor] = None,
    ) -> None:
        """
        计算奖励和代价的回报 & 优势。

        奖励侧: 标准 GAE(γ, λ)
        代价侧: GAE(γ_c, λ_c) 使用独立的折扣和 λ 参数
        """
        # 1. 奖励侧: 调用父类
        super().compute_returns_and_advantage(last_values, dones)

        # 2. 代价侧: 自行计算 GAE
        if self.costs is None:
            return

        last_cv = (
            last_cost_values.cpu().numpy().flatten()
            if last_cost_values is not None
            else np.zeros(self.n_envs, dtype=np.float32)
        )

        last_gae_cost = np.zeros(self.n_envs, dtype=np.float32)

        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_cost_values = last_cv
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_cost_values = self.cost_values[step + 1]

            delta = (
                self.costs[step]
                + self.cost_gamma * next_non_terminal * next_cost_values
                - self.cost_values[step]
            )
            last_gae_cost = (
                delta
                + self.cost_gamma * self.cost_gae_lambda * next_non_terminal * last_gae_cost
            )
            self.cost_advantages[step] = last_gae_cost

        self.cost_returns = self.cost_advantages + self.cost_values


# ============================================================================
# TP-SPO 算法主体
# ============================================================================

class TPSPO(PPO):
    """
    Terrain-Predictive Safe Policy Optimization.

    在 PPO 基础上增加三大机制:
    1. 双头 Critic (reward + cost) — 精确估计代价价值
    2. 前瞻性代价 — 利用地形剖面预测未来风险
    3. 自适应 Lagrangian — λ 基于 V_c 前瞻更新

    超参数:
        cost_limit:         约束限制 d
        lagrangian_lr:      λ 学习率
        lagrangian_init:    λ 初始值
        lagrangian_max:     λ 上界
        predictive_beta:    前瞻权重 β (V_c 对 λ 更新的贡献)
        cost_vf_coef:       安全 Critic 损失权重
        terrain_obs_slice:  观测中地形剖面的索引切片 (start, end)
        terrain_grad_slice: 观测中地形梯度的索引切片 (start, end)
        clearance_obs_idx:  观测中净空误差的索引 (单个 int)
        abs_clearance_idx:  观测中绝对净空的索引 (单个 int)
        adaptive_margin_alpha: 自适应安全裕度系数 α
        base_safety_clearance: 基础安全净空阈值 (m)
    """

    def __init__(
        self,
        policy: Union[str, Type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        # === TP-SPO 特有参数 ===
        cost_limit: float = 1.0,
        lagrangian_lr: float = 0.01,
        lagrangian_init: float = 0.001,
        lagrangian_max: float = 5.0,
        predictive_beta: float = 0.3,
        cost_vf_coef: float = 0.5,
        cost_gamma: float = 0.995,
        cost_gae_lambda: float = 0.97,
        # 观测空间中地形信息的位置 (v2: 28维)
        # [0:9]vehicle, [9:12]current, [12:14]heading_err, [14:24]terrain, [24:26]gradient, [26]clearance_err, [27]abs_clearance
        terrain_obs_slice: Tuple[int, int] = (14, 24),
        terrain_grad_slice: Tuple[int, int] = (24, 26),
        clearance_obs_idx: int = 26,
        abs_clearance_idx: int = 27,
        adaptive_margin_alpha: float = 0.5,
        base_safety_clearance: float = 5.0,
        terrain_profile_max_dist: float = 50.0,
        max_clearance_norm: float = 30.0,
        # === 消融研究标志位 ===
        enable_predictive_cost: bool = True,
        enable_dual_critic: bool = True,
        enable_adaptive_margin: bool = True,
        enable_gradient_aware: bool = True,
        # === PPO 标准参数 ===
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 4096,
        batch_size: int = 256,
        n_epochs: int = 5,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        clip_range_vf: Union[None, float, Schedule] = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.02,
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
        # --- 存储 TP-SPO 参数 ---
        self.cost_limit = cost_limit
        self.lagrangian_lr = lagrangian_lr
        self.lagrangian_init = lagrangian_init
        self.lagrangian_max = lagrangian_max
        self.predictive_beta = predictive_beta
        self.cost_vf_coef = cost_vf_coef
        self.cost_gamma = cost_gamma
        self.cost_gae_lambda = cost_gae_lambda

        # 观测空间索引
        self.terrain_obs_slice = terrain_obs_slice
        self.terrain_grad_slice = terrain_grad_slice
        self.clearance_obs_idx = clearance_obs_idx
        self.abs_clearance_idx = abs_clearance_idx

        # 自适应安全裕度
        self.adaptive_margin_alpha = adaptive_margin_alpha
        self.base_safety_clearance = base_safety_clearance
        self.terrain_profile_max_dist = terrain_profile_max_dist
        self.max_clearance_norm = max_clearance_norm

        # 消融研究标志位
        self.enable_predictive_cost = enable_predictive_cost
        self.enable_dual_critic = enable_dual_critic
        self.enable_adaptive_margin = enable_adaptive_margin
        self.enable_gradient_aware = enable_gradient_aware

        # Lagrangian 状态
        self._lagrangian_multiplier = lagrangian_init
        self._batch_costs: List[float] = []
        self._avg_cost = 0.0
        self._avg_cost_value = 0.0  # V_c 的平均值

        # Cost critic (延迟初始化)
        self.cost_critic: Optional[DualCriticNetwork] = None
        self.cost_critic_optimizer: Optional[torch.optim.Adam] = None

        # 统计追踪
        self._episode_predictive_costs: List[float] = []
        self._terrain_complexity_history: List[float] = []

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
            _init_setup_model=False,
        )

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        """设置模型: 替换 buffer + 创建安全 Critic。"""
        super()._setup_model()

        # 1. 替换为 TP-SPO rollout buffer
        self.rollout_buffer = TPSPORolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            device=self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            cost_gamma=self.cost_gamma,
            cost_gae_lambda=self.cost_gae_lambda,
        )

        # 2. 创建安全 Critic (复用 policy 的特征提取器维度)
        #    SB3 的 ActorCriticPolicy 在 mlp_extractor 后有 latent_dim_vf
        feature_dim = self.policy.mlp_extractor.latent_dim_vf
        self.cost_critic = DualCriticNetwork(
            feature_dim=feature_dim, hidden_dim=64
        ).to(self.device)

        self.cost_critic_optimizer = torch.optim.Adam(
            self.cost_critic.parameters(), lr=1e-3
        )

    # ------------------------------------------------------------------
    # 前瞻性代价计算
    # ------------------------------------------------------------------

    def _compute_predictive_cost(
        self, obs: np.ndarray, info: Dict[str, Any]
    ) -> float:
        """
        计算前瞻性代价。

        结合: (a) SafeRLWrapper 的即时代价 + (b) 地形剖面预测代价

        地形预测代价的逻辑:
        - 从 obs 中提取 10 维地形剖面 (归一化后的相对高度差)
        - 正值表示地形高于 AUV (危险)
        - 对每个前方采样点，估算到达该点时的预期净空
        - 若预期净空 < 自适应阈值，则产生前瞻代价

        Args:
            obs: 当前观测 (28维)
            info: 环境 info dict (含 'cost', 'clearance' 等)

        Returns:
            total_predictive_cost: 综合代价
        """
        # (a) 即时代价 (来自 SafeRLWrapper)
        instant_cost = info.get('cost', 0.0)

        # 如果禁用前瞻性代价，仅返回即时代价
        if not self.enable_predictive_cost:
            return instant_cost

        # (b) 地形前瞻代价
        if obs.ndim == 2:
            obs_flat = obs[0]
        else:
            obs_flat = obs

        # 提取地形剖面和梯度
        terrain_profile = obs_flat[self.terrain_obs_slice[0]:self.terrain_obs_slice[1]]
        terrain_gradient = obs_flat[self.terrain_grad_slice[0]:self.terrain_grad_slice[1]]
        abs_clearance_norm = obs_flat[self.abs_clearance_idx]

        # 反归一化绝对净空
        current_clearance = abs_clearance_norm * self.max_clearance_norm

        # 反归一化地形剖面: profile[i] = (terrain_z_at_point - auv_z) / NORM
        # 正值 = 地形高于AUV = 危险; 负值 = 安全
        # TERRAIN_PROFILE_NORM 在 env 中为 20.0
        terrain_norm = 20.0
        relative_heights = terrain_profile * terrain_norm  # 地形相对高度差 (m)

        # 自适应安全裕度: 梯度越大 → 安全阈值越高
        gradient_magnitude = np.sqrt(terrain_gradient[0]**2 + terrain_gradient[1]**2)
        # 反归一化梯度 (TERRAIN_GRADIENT_NORM = 0.5 in env)
        gradient_magnitude *= 0.5
        
        # 检查是否启用自适应安全裕度和梯度感知
        if self.enable_adaptive_margin and self.enable_gradient_aware:
            effective_safety_clearance = self.base_safety_clearance * (
                1.0 + self.adaptive_margin_alpha * gradient_magnitude
            )
        elif self.enable_adaptive_margin:
            # 只启用自适应但不考虑梯度
            effective_safety_clearance = self.base_safety_clearance * 1.2  # 固定增值
        else:
            # 禁用自适应，使用固定基础安全净空
            effective_safety_clearance = self.base_safety_clearance

        # 前瞻代价计算
        # 对距离 5m, 10m, ..., 50m 的前方采样点
        n_points = terrain_profile.shape[0]
        distances = np.linspace(5.0, self.terrain_profile_max_dist, n_points)

        predictive_cost = 0.0
        # 距离衰减权重: 近处权重大
        decay_weights = np.exp(-0.02 * distances)
        decay_weights /= decay_weights.sum()

        for i in range(n_points):
            # 预期到达该点时的净空估计
            # 当前净空 + 地形相对变化 (负值意味着需要更深)
            # relative_heights[i] > 0 表示地形上升到接近/超过 AUV
            predicted_clearance = current_clearance - relative_heights[i]

            # 代价: 低于安全阈值时产生
            if predicted_clearance < effective_safety_clearance:
                violation = effective_safety_clearance - predicted_clearance
                # 平滑代价: 逐渐增加
                point_cost = violation / effective_safety_clearance
                predictive_cost += decay_weights[i] * point_cost

        # 组合: 即时代价 + 前瞻代价 (前瞻代价缩放到合理范围)
        total_cost = instant_cost + predictive_cost

        return total_cost

    def _compute_terrain_complexity(self, obs: np.ndarray) -> float:
        """
        从观测中计算地形复杂度指标。

        用于自适应 Lagrangian 更新: 复杂地形中更积极地更新 λ。

        Returns:
            complexity: [0, 1] 范围的复杂度指标
        """
        if obs.ndim == 2:
            obs_flat = obs[0]
        else:
            obs_flat = obs

        terrain_profile = obs_flat[self.terrain_obs_slice[0]:self.terrain_obs_slice[1]]
        terrain_gradient = obs_flat[self.terrain_grad_slice[0]:self.terrain_grad_slice[1]]

        # 复杂度 = 剖面变化率 + 梯度幅值
        profile_variation = np.std(terrain_profile)
        gradient_magnitude = np.sqrt(terrain_gradient[0]**2 + terrain_gradient[1]**2)

        complexity = np.clip(profile_variation + gradient_magnitude, 0.0, 1.0)
        return float(complexity)

    # ------------------------------------------------------------------
    # 安全 Critic 前向传播
    # ------------------------------------------------------------------

    def _predict_cost_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        使用安全 Critic 预测代价价值 V_c(s)。

        复用 PPO 策略网络的特征提取器，仅通过独立的 cost_head 输出。
        """
        with torch.no_grad():
            features = self.policy.extract_features(obs, self.policy.vf_features_extractor)
            latent_vf = self.policy.mlp_extractor.forward_critic(features)
        # cost_head 可训练，但 features 来自 policy 的 VF 分支
        return self.cost_critic(latent_vf)

    # ------------------------------------------------------------------
    # Rollout 收集 (重写)
    # ------------------------------------------------------------------

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        收集 rollouts，包含前瞻性代价和安全 Critic 估计。
        """
        assert self._last_obs is not None
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        self._batch_costs = []
        batch_cost_values = []

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(self._last_obs).float().to(self.device)
                actions, values, log_probs = self.policy(obs_tensor)

                # 安全 Critic 预测
                cost_value = self._predict_cost_value(obs_tensor)

            actions_np = actions.cpu().numpy()
            clipped_actions = actions_np
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(
                    actions_np, self.action_space.low, self.action_space.high
                )

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            # === 核心: 前瞻性代价计算 ===
            costs = np.array(
                [
                    self._compute_predictive_cost(new_obs[i:i+1], info)
                    for i, info in enumerate(infos)
                ],
                dtype=np.float32,
            )

            self._batch_costs.extend(costs.tolist())
            batch_cost_values.append(cost_value.cpu().numpy().flatten())

            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions_np = actions_np.reshape(-1, 1)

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

            # === 拉格朗日调整奖励 ===
            adjusted_rewards = rewards - self._lagrangian_multiplier * costs

            rollout_buffer.add(
                self._last_obs,
                actions_np,
                adjusted_rewards,
                self._last_episode_starts,
                values,
                log_probs,
                cost=costs,
                cost_value=cost_value,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones

        # 最后一步的 value 估计
        with torch.no_grad():
            last_obs_tensor = torch.as_tensor(new_obs).float().to(self.device)
            values = self.policy.predict_values(last_obs_tensor)
            last_cost_values = self._predict_cost_value(last_obs_tensor)

        rollout_buffer.compute_returns_and_advantage(
            last_values=values,
            dones=dones,
            last_cost_values=last_cost_values,
        )

        # 记录 V_c 均值 (用于自适应 Lagrangian)
        self._avg_cost_value = float(
            np.mean(np.concatenate(batch_cost_values))
        )

        callback.on_rollout_end()
        return True

    # ------------------------------------------------------------------
    # 训练 (重写)
    # ------------------------------------------------------------------

    def train(self) -> None:
        """训练策略 + 安全 Critic + 自适应 Lagrangian 更新。"""
        # 1. 计算当前 batch 平均代价
        if self._batch_costs:
            self._avg_cost = np.mean(self._batch_costs)

        # 2. 自适应 Lagrangian 更新 (含前瞻)
        self._update_lagrangian_predictive()

        # 3. PPO 策略更新
        super().train()

        # 4. 安全 Critic 更新
        self._update_cost_critic()

        # 5. 日志
        if self.logger is not None:
            self.logger.record("tp_spo/lagrangian_multiplier", self._lagrangian_multiplier)
            self.logger.record("tp_spo/avg_predictive_cost", self._avg_cost)
            self.logger.record("tp_spo/avg_cost_value", self._avg_cost_value)
            self.logger.record("tp_spo/cost_limit", self.cost_limit)
            self.logger.record("tp_spo/cost_violation", self._avg_cost - self.cost_limit)
            self.logger.record(
                "tp_spo/constraint_satisfied",
                int(self._avg_cost <= self.cost_limit),
            )

    def _update_lagrangian_predictive(self) -> None:
        """
        自适应拉格朗日更新 (TP-SPO 核心之一)。

        公式:
            λ_{t+1} = clip(λ_t + lr_λ * (J_c + β * V̄_c - d), 0, λ_max)

        当 V̄_c (安全 Critic 的平均预测) 高时，说明未来有更多代价风险，
        λ 会主动升高以抑制高风险动作，实现预防性安全约束。
        
        消融: 如果 enable_dual_critic=False，则 V̄_c 设为0，退化为标准Lagrangian。
        """
        # J_c: 当前 batch 平均代价
        # V̄_c: 安全 Critic 的平均预测值 (如果enable_dual_critic则为0)
        # d: cost_limit

        cost_value_term = 0.0
        if self.enable_dual_critic:
            cost_value_term = self.predictive_beta * self._avg_cost_value

        predictive_violation = (
            self._avg_cost
            + cost_value_term
            - self.cost_limit
        )

        delta_lambda = self.lagrangian_lr * predictive_violation

        self._lagrangian_multiplier = float(
            np.clip(
                self._lagrangian_multiplier + delta_lambda,
                0.0,
                self.lagrangian_max,
            )
        )

    def _update_cost_critic(self) -> None:
        """
        更新安全 Critic V_c(s) — TD(λ) 回归损失。
        """
        # 如果禁用双头Critic，跳过更新
        if not self.enable_dual_critic:
            return
            
        if self.cost_critic is None:
            return

        buffer = self.rollout_buffer
        if not hasattr(buffer, 'cost_returns') or buffer.cost_returns is None:
            return

        # 获取所有观测和代价回报
        all_obs = torch.as_tensor(
            buffer.observations.reshape(-1, *buffer.obs_shape)
        ).float().to(self.device)
        all_cost_returns = torch.as_tensor(
            buffer.cost_returns.reshape(-1)
        ).float().to(self.device)

        # 分批次更新 (避免 OOM)
        batch_size = min(512, all_obs.shape[0])
        n_batches = all_obs.shape[0] // batch_size

        self.cost_critic.train()
        total_loss = 0.0

        for epoch in range(3):  # 少量 epoch, 避免过拟合
            indices = np.random.permutation(all_obs.shape[0])
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = start + batch_size
                batch_indices = indices[start:end]

                obs_batch = all_obs[batch_indices]
                target_batch = all_cost_returns[batch_indices]

                # 提取 VF 特征 (来自 policy, detach)
                with torch.no_grad():
                    features = self.policy.extract_features(
                        obs_batch, self.policy.vf_features_extractor
                    )
                    latent_vf = self.policy.mlp_extractor.forward_critic(features)

                predicted = self.cost_critic(latent_vf).squeeze(-1)
                loss = nn.functional.mse_loss(predicted, target_batch)

                self.cost_critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), 0.5)
                self.cost_critic_optimizer.step()

                total_loss += loss.item()

        if self.logger is not None and n_batches > 0:
            self.logger.record(
                "tp_spo/cost_critic_loss",
                total_loss / (3 * n_batches),
            )

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save(self, path: str, *args, **kwargs) -> None:
        """保存模型 + TP-SPO 额外参数 + 安全 Critic。"""
        if 'exclude' not in kwargs:
            kwargs['exclude'] = []

        super().save(path, *args, **kwargs)

        base_path = path[:-4] if path.endswith('.zip') else path

        # 保存 TP-SPO 参数
        tpspo_data = {
            'lagrangian_multiplier': self._lagrangian_multiplier,
            'cost_limit': self.cost_limit,
            'lagrangian_lr': self.lagrangian_lr,
            'lagrangian_max': self.lagrangian_max,
            'lagrangian_init': self.lagrangian_init,
            'predictive_beta': self.predictive_beta,
            'cost_vf_coef': self.cost_vf_coef,
            'cost_gamma': self.cost_gamma,
            'cost_gae_lambda': self.cost_gae_lambda,
            'adaptive_margin_alpha': self.adaptive_margin_alpha,
            'base_safety_clearance': self.base_safety_clearance,
            'terrain_obs_slice': self.terrain_obs_slice,
            'terrain_grad_slice': self.terrain_grad_slice,
            'clearance_obs_idx': self.clearance_obs_idx,
            'abs_clearance_idx': self.abs_clearance_idx,
            'avg_cost': self._avg_cost,
            'avg_cost_value': self._avg_cost_value,
        }
        with open(base_path + '_tpspo.pkl', 'wb') as f:
            pickle.dump(tpspo_data, f)

        # 保存安全 Critic
        if self.cost_critic is not None:
            torch.save(
                self.cost_critic.state_dict(),
                base_path + '_cost_critic.pt',
            )

    @classmethod
    def load(
        cls,
        path: str,
        env: Optional[GymEnv] = None,
        device: Union[torch.device, str] = "auto",
        **kwargs,
    ) -> "TPSPO":
        """加载模型 + TP-SPO 参数 + 安全 Critic。"""
        import os

        base_path = path[:-4] if path.endswith('.zip') else path

        # 加载 TP-SPO 参数
        tpspo_path = base_path + '_tpspo.pkl'
        tpspo_data = {}
        if os.path.exists(tpspo_path):
            with open(tpspo_path, 'rb') as f:
                tpspo_data = pickle.load(f)

        # 从 kwargs / tpspo_data 提取自定义参数 (避免传给 PPO)
        pop_keys = [
            'cost_limit', 'lagrangian_lr', 'lagrangian_init', 'lagrangian_max',
            'predictive_beta', 'cost_vf_coef', 'cost_gamma', 'cost_gae_lambda',
            'adaptive_margin_alpha', 'base_safety_clearance',
            'terrain_obs_slice', 'terrain_grad_slice',
            'clearance_obs_idx', 'abs_clearance_idx',
        ]
        custom = {}
        for k in pop_keys:
            if k in kwargs:
                custom[k] = kwargs.pop(k)
            elif k in tpspo_data:
                custom[k] = tpspo_data[k]

        # 调用 PPO.load
        model = super().load(path, env=env, device=device, **kwargs)

        # 设置 TP-SPO 参数
        for k, v in custom.items():
            setattr(model, k, v)

        if 'lagrangian_multiplier' in tpspo_data:
            model._lagrangian_multiplier = tpspo_data['lagrangian_multiplier']
        if 'avg_cost' in tpspo_data:
            model._avg_cost = tpspo_data['avg_cost']

        # 初始化和加载安全 Critic
        if model.cost_critic is None:
            feature_dim = model.policy.mlp_extractor.latent_dim_vf
            model.cost_critic = DualCriticNetwork(
                feature_dim=feature_dim, hidden_dim=64
            ).to(model.device)
            model.cost_critic_optimizer = torch.optim.Adam(
                model.cost_critic.parameters(), lr=1e-3
            )

        critic_path = base_path + '_cost_critic.pt'
        if os.path.exists(critic_path):
            model.cost_critic.load_state_dict(
                torch.load(critic_path, map_location=model.device)
            )

        return model

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    def get_safe_rl_stats(self) -> Dict[str, Any]:
        return {
            'lagrangian_multiplier': self._lagrangian_multiplier,
            'avg_cost': self._avg_cost,
            'avg_cost_value': self._avg_cost_value,
            'cost_limit': self.cost_limit,
            'cost_violation': self._avg_cost - self.cost_limit,
            'predictive_beta': self.predictive_beta,
            'constraint_satisfied': self._avg_cost <= self.cost_limit,
        }

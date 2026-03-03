#!/usr/bin/env python3
"""
TP-SPO (Terrain-Predictive Safe Policy Optimization) 训练脚本。

从 Phase 1 PPO 预训练模型出发，使用 TP-SPO 进行安全微调。

使用示例:
    # 使用默认配置
    python safe_rl/train_tp_spo.py

    # 自定义参数
    python safe_rl/train_tp_spo.py \
        --config safe_rl/configs/tp_spo_v2.yaml \
        --timesteps 2000000 \
        --exp-name E6_tp_spo

Author: Wang Zihao
Date: 2026-02-27
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from safe_rl.algorithms.tp_spo import TPSPO, TPSPORolloutBuffer
from safe_rl.train import make_safe_env


# ============================================================================
# TP-SPO 专用回调
# ============================================================================


class TPSPOLoggerCallback(BaseCallback):
    """记录 TP-SPO 特有的训练指标。"""

    def __init__(self, log_freq: int = 500, verbose: int = 1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self._n_calls = 0

    def _on_step(self) -> bool:
        self._n_calls += 1
        if self._n_calls % self.log_freq != 0:
            return True

        model = self.model
        if not hasattr(model, 'get_safe_rl_stats'):
            return True

        stats = model.get_safe_rl_stats()

        if self.verbose >= 1 and self._n_calls % (self.log_freq * 10) == 0:
            print(
                f"  [TP-SPO] λ={stats['lagrangian_multiplier']:.4f}, "
                f"avg_cost={stats['avg_cost']:.4f}, "
                f"V_c={stats['avg_cost_value']:.4f}, "
                f"limit={stats['cost_limit']:.2f}, "
                f"satisfied={'✓' if stats['constraint_satisfied'] else '✗'}"
            )

        return True


# ============================================================================
# 主训练函数
# ============================================================================


def train_tp_spo(
    config_path: str = 'safe_rl/configs/tp_spo_v2.yaml',
    exp_name: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    timesteps_override: Optional[int] = None,
    pretrained_override: Optional[str] = None,
    cost_limit_override: Optional[float] = None,
    predictive_beta_override: Optional[float] = None,
    base_safety_clearance_override: Optional[float] = None,
    lagrangian_lr_override: Optional[float] = None,
    n_envs_override: Optional[int] = None,
    seed_override: Optional[int] = None,
    device_override: Optional[str] = None,
    verbose: int = 1,
) -> str:
    """
    TP-SPO 训练主函数。

    Args:
        config_path: 配置文件路径
        exp_name: 实验名称 (覆盖配置)
        timesteps_override: 覆盖训练步数
        pretrained_override: 覆盖预训练模型路径
        verbose: 详细程度

    Returns:
        最终模型保存路径
    """
    # 1. 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    tp_cfg = config.get('tp_spo', {})
    ppo_cfg = config.get('ppo', {})
    train_cfg = config.get('training', {})
    output_cfg = config.get('output', {})

    # 2. 参数解析
    cost_limit = cost_limit_override if cost_limit_override is not None else tp_cfg.get('cost_limit', 1.0)
    lagrangian_lr = lagrangian_lr_override if lagrangian_lr_override is not None else tp_cfg.get('lagrangian_lr', 0.01)
    lagrangian_init = tp_cfg.get('lagrangian_init', 0.001)
    lagrangian_max = tp_cfg.get('lagrangian_max', 5.0)
    predictive_beta = predictive_beta_override if predictive_beta_override is not None else tp_cfg.get('predictive_beta', 0.3)
    cost_vf_coef = tp_cfg.get('cost_vf_coef', 0.5)
    cost_gamma = tp_cfg.get('cost_gamma', 0.995)
    cost_gae_lambda = tp_cfg.get('cost_gae_lambda', 0.97)
    adaptive_margin_alpha = tp_cfg.get('adaptive_margin_alpha', 0.5)
    base_safety_clearance = base_safety_clearance_override if base_safety_clearance_override is not None else tp_cfg.get('base_safety_clearance', 5.0)

    learning_rate = ppo_cfg.get('learning_rate', 3e-4)
    n_steps = ppo_cfg.get('n_steps', 4096)
    batch_size = ppo_cfg.get('batch_size', 256)
    n_epochs = ppo_cfg.get('n_epochs', 5)
    gamma = ppo_cfg.get('gamma', 0.995)
    gae_lambda = ppo_cfg.get('gae_lambda', 0.95)
    clip_range = ppo_cfg.get('clip_range', 0.2)
    ent_coef = ppo_cfg.get('ent_coef', 0.02)
    vf_coef = ppo_cfg.get('vf_coef', 0.5)
    max_grad_norm = ppo_cfg.get('max_grad_norm', 0.5)
    net_arch = ppo_cfg.get('net_arch', [128, 128])

    total_timesteps = timesteps_override or train_cfg.get('total_timesteps', 2_000_000)
    pretrained_path = pretrained_override or train_cfg.get('pretrained_model')
    scenario = train_cfg.get('scenario', 'terrain_following/curriculum_v2/level3_hard')
    n_envs = int(n_envs_override if n_envs_override is not None else train_cfg.get('n_envs', 8))
    seed = int(seed_override if seed_override is not None else train_cfg.get('seed', 42))
    device = device_override or train_cfg.get('device', 'auto')

    if n_envs < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}")

    # 3. 输出目录
    configured_dir = output_cfg.get('dir', 'safe_rl/results/E6_tp_spo')
    default_exp_name = configured_dir.split('/')[-1]
    exp_name = exp_name or default_exp_name
    if output_dir_override is not None:
        exp_dir = output_dir_override
    else:
        exp_dir = os.path.join('safe_rl/results', exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    log_dir = os.path.join(exp_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    tb_log = os.path.join(exp_dir, 'tb_logs')

    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"TP-SPO Training (Terrain-Predictive Safe Policy Optimization)")
        print(f"{'='*60}")
        print(f"Scenario: {scenario}")
        print(f"Cost limit: {cost_limit}")
        print(f"Predictive β: {predictive_beta}")
        print(f"Adaptive margin α: {adaptive_margin_alpha}")
        print(f"Base safety clearance: {base_safety_clearance}m")
        print(f"λ init/max: {lagrangian_init}/{lagrangian_max}")
        print(f"λ lr: {lagrangian_lr}")
        print(f"PPO lr: {learning_rate}, n_steps: {n_steps}")
        print(f"n_envs: {n_envs}")
        print(f"device: {device}")
        print(f"Total timesteps: {total_timesteps:,}")
        print(f"Pretrained: {pretrained_path}")
        print(f"Output: {exp_dir}")
        print(f"{'='*60}\n")

    # 4. 创建环境
    np.random.seed(seed)
    env_fns = [
        make_safe_env(scenario, seed=seed, rank=i, log_dir=log_dir)
        for i in range(n_envs)
    ]
    env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    # 5. 创建 / 加载模型
    policy_kwargs = {'net_arch': net_arch}

    if pretrained_path and os.path.exists(pretrained_path):
        if verbose > 0:
            print(f"Loading pretrained model: {pretrained_path}")

        # 加载预训练 PPO 权重到 TP-SPO
        # 先创建 TP-SPO 实例以获取正确的 buffer 和 cost critic
        model = TPSPO(
            'MlpPolicy',
            env,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_init=lagrangian_init,
            lagrangian_max=lagrangian_max,
            predictive_beta=predictive_beta,
            cost_vf_coef=cost_vf_coef,
            cost_gamma=cost_gamma,
            cost_gae_lambda=cost_gae_lambda,
            adaptive_margin_alpha=adaptive_margin_alpha,
            base_safety_clearance=base_safety_clearance,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            verbose=verbose,
            seed=seed,
            device=device,
        )

        # 从预训练模型载入策略网络权重
        pretrained = PPO.load(pretrained_path, device=model.device)
        model.policy.load_state_dict(pretrained.policy.state_dict())
        del pretrained

        if verbose > 0:
            print(f"  Loaded pretrained policy weights.")
            print(f"  TP-SPO cost critic initialized randomly (will be trained).")
    else:
        model = TPSPO(
            'MlpPolicy',
            env,
            cost_limit=cost_limit,
            lagrangian_lr=lagrangian_lr,
            lagrangian_init=lagrangian_init,
            lagrangian_max=lagrangian_max,
            predictive_beta=predictive_beta,
            cost_vf_coef=cost_vf_coef,
            cost_gamma=cost_gamma,
            cost_gae_lambda=cost_gae_lambda,
            adaptive_margin_alpha=adaptive_margin_alpha,
            base_safety_clearance=base_safety_clearance,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            verbose=verbose,
            seed=seed,
            device=device,
        )

    # 6. 回调
    callbacks = [
        TPSPOLoggerCallback(log_freq=500, verbose=verbose),
        CheckpointCallback(
            save_freq=max(total_timesteps // 10, 10000),
            save_path=os.path.join(exp_dir, 'checkpoints'),
            name_prefix='tp_spo',
        ),
    ]

    # 7. 训练
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )

    # 8. 保存
    model_path = os.path.join(exp_dir, 'final_model')
    model.save(model_path)
    model_path += '.zip'

    # 保存训练配置（记录“实际生效参数”，而非仅原始 YAML）
    final_stats = model.get_safe_rl_stats()
    effective_tp_spo_params = {
        'cost_limit': float(cost_limit),
        'lagrangian_lr': float(lagrangian_lr),
        'lagrangian_init': float(lagrangian_init),
        'lagrangian_max': float(lagrangian_max),
        'predictive_beta': float(predictive_beta),
        'cost_vf_coef': float(cost_vf_coef),
        'cost_gamma': float(cost_gamma),
        'cost_gae_lambda': float(cost_gae_lambda),
        'adaptive_margin_alpha': float(adaptive_margin_alpha),
        'base_safety_clearance': float(base_safety_clearance),
    }
    run_config = {
        'algorithm': 'TP-SPO',
        'config_path': config_path,
        'scenario': scenario,
        'total_timesteps': int(total_timesteps),
        'pretrained_model': pretrained_path,
        'tp_spo_params': effective_tp_spo_params,
        'ppo_params': ppo_cfg,
        'final_stats': {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in final_stats.items()
        },
    }
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(run_config, f, default_flow_style=False, sort_keys=False)

    if verbose > 0:
        print(f"\n{'='*60}")
        print(f"TP-SPO Training Completed!")
        print(f"Final λ: {final_stats['lagrangian_multiplier']:.4f}")
        print(f"Final avg cost (predictive): {final_stats['avg_cost']:.4f}")
        print(f"Final V_c mean: {final_stats['avg_cost_value']:.4f}")
        print(f"Model saved: {model_path}")
        print(f"{'='*60}\n")

    env.close()
    return model_path


def parse_args():
    parser = argparse.ArgumentParser(description='TP-SPO Training')
    parser.add_argument('--config', type=str, default='safe_rl/configs/tp_spo_v2.yaml',
                        help='TP-SPO 配置文件路径')
    parser.add_argument('--exp-name', type=str, default=None, help='实验名称')
    parser.add_argument('--output-dir', type=str, default=None, help='覆盖输出目录')
    parser.add_argument('--timesteps', type=int, default=None, help='覆盖训练步数')
    parser.add_argument('--pretrained', type=str, default=None, help='覆盖预训练模型')
    parser.add_argument('--cost-limit', type=float, default=None, help='覆盖 TP-SPO cost_limit')
    parser.add_argument('--predictive-beta', type=float, default=None, help='覆盖 TP-SPO predictive_beta')
    parser.add_argument('--base-safety-clearance', type=float, default=None, help='覆盖 TP-SPO base_safety_clearance (m)')
    parser.add_argument('--lagrangian-lr', type=float, default=None, help='覆盖 TP-SPO lagrangian_lr')
    parser.add_argument('--n-envs', type=int, default=None, help='并行环境数（覆盖 training.n_envs）')
    parser.add_argument('--seed', type=int, default=None, help='随机种子（覆盖 training.seed）')
    parser.add_argument('--device', type=str, default=None, help='训练设备，如 cpu/cuda/auto（覆盖 training.device）')
    parser.add_argument('--verbose', type=int, default=1, help='详细程度')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_tp_spo(
        config_path=args.config,
        exp_name=args.exp_name,
        output_dir_override=args.output_dir,
        timesteps_override=args.timesteps,
        pretrained_override=args.pretrained,
        cost_limit_override=args.cost_limit,
        predictive_beta_override=args.predictive_beta,
        base_safety_clearance_override=args.base_safety_clearance,
        lagrangian_lr_override=args.lagrangian_lr,
        n_envs_override=args.n_envs,
        seed_override=args.seed,
        device_override=args.device,
        verbose=args.verbose,
    )

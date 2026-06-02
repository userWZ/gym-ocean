#!/usr/bin/env python3
from __future__ import annotations

"""
统一的 DRL 训练脚本

功能：
- 单场景训练入口
- 支持 PPO/SAC/TD3/DDPG 算法
- 支持模型迁移学习（从已有 best_model.zip 继续）
- 支持从 YAML 配置文件加载超参数

Usage:
    # 训练单个场景
    python algorithms/baseline/train.py --scenario path_following/tests/test_path

    # 使用配置文件
    python algorithms/baseline/train.py --scenario path_following/default --config configs/ppo.yaml

    # 从预训练模型继续训练
    python algorithms/baseline/train.py --scenario path_following/default \\
        --pretrained results/.../best_model.zip

    # 快速测试训练
    python algorithms/baseline/train.py --scenario path_following/tests/test_path \\
        --timesteps 10000 --n-envs 2
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any

import yaml
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

OUTPUT_ROOT = Path(__file__).parent / 'output'
RESULT_ROOT = Path(__file__).parent / 'result'

from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

import gym_ocean


# ==============================================================================
# 算法映射
# ==============================================================================

ALGORITHMS = {
    'ppo': PPO,
    'sac': SAC,
    'td3': TD3,
    'ddpg': DDPG,
}


# ==============================================================================
# 默认超参数
# ==============================================================================

DEFAULT_PPO_CONFIG = {
    'learning_rate': 3e-4,
    'n_steps': 2048,
    'batch_size': 128,
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.01,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'policy_kwargs': {
        'net_arch': {'pi': [256, 256], 'vf': [256, 256]}
    },
}

DEFAULT_SAC_CONFIG = {
    'learning_rate': 3e-4,
    'buffer_size': 1_000_000,
    'learning_starts': 1000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 'auto',
    'policy_kwargs': {
        'net_arch': {'pi': [256, 256], 'qf': [256, 256]}
    },
}

DEFAULT_TD3_CONFIG = {
    'learning_rate': 1e-3,
    'buffer_size': 1_000_000,
    'learning_starts': 1000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'policy_delay': 2,
    'target_policy_noise': 0.2,
    'target_noise_clip': 0.5,
    'policy_kwargs': {
        'net_arch': {'pi': [256, 256], 'qf': [256, 256]}
    },
}

DEFAULT_DDPG_CONFIG = {
    'learning_rate': 1e-3,
    'buffer_size': 1_000_000,
    'learning_starts': 1000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'policy_kwargs': {
        'net_arch': {'pi': [256, 256], 'qf': [256, 256]}
    },
}


# ==============================================================================
# 环境创建函数
# ==============================================================================

def make_env(scenario: str, seed: int = 0, rank: int = 0):
    """Create environment from scenario config."""
    def _init():
        env = gym_ocean.make(scenario)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def create_vec_env(scenario: str, n_envs: int = 1, seed: int = 0):
    """Create vectorized environment."""
    if n_envs == 1:
        return DummyVecEnv([make_env(scenario, seed=seed, rank=0)])
    else:
        return SubprocVecEnv([
            make_env(scenario, seed=seed, rank=i) 
            for i in range(n_envs)
        ])


def maybe_wrap_vec_normalize(train_env, eval_env, config: Optional[Dict], gamma: float):
    """Wrap VecNormalize 以归一化原始物理观测/奖励。

    自 6ff343e (2026-04-14) 起 gym_ocean 环境只输出 raw 物理量
    （含 energy 维度量级 [0, 10000]），训练侧必须显式归一化才能让 policy
    学到合理映射。因此 normalize_obs 的默认值为 True；如需关闭，请在
    config 中显式设置 normalize_obs=false。

    normalize_reward 默认 False：on-policy（PPO）开启通常有益，但 off-policy
    （SAC/TD3/DDPG）的 replay buffer 反归一化复杂，需手动评估收益。
    """
    config = config or {}
    normalize_obs = bool(config.get("normalize_obs", True))
    normalize_reward = bool(config.get("normalize_reward", False))
    print(
        f"[VecNormalize] normalize_obs={normalize_obs}, "
        f"normalize_reward={normalize_reward}"
    )
    if not (normalize_obs or normalize_reward):
        return train_env, eval_env

    clip_obs = float(config.get("clip_obs", 10.0))
    clip_reward = float(config.get("clip_reward", 10.0))
    train_env = VecNormalize(
        train_env,
        norm_obs=normalize_obs,
        norm_reward=normalize_reward,
        clip_obs=clip_obs,
        clip_reward=clip_reward,
        gamma=gamma,
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=normalize_obs,
        norm_reward=False,
        clip_obs=clip_obs,
        gamma=gamma,
        training=False,
    )
    return train_env, eval_env


# ==============================================================================
# 配置加载
# ==============================================================================

def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_algo_kwargs(algo: str, config: Optional[Dict] = None) -> Dict[str, Any]:
    """Get algorithm-specific hyperparameters."""
    if algo == 'ppo':
        base_config = DEFAULT_PPO_CONFIG.copy()
    elif algo == 'sac':
        base_config = DEFAULT_SAC_CONFIG.copy()
    elif algo == 'td3':
        base_config = DEFAULT_TD3_CONFIG.copy()
    elif algo == 'ddpg':
        base_config = DEFAULT_DDPG_CONFIG.copy()
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
    
    # Override with custom config
    if config:
        for key in ['learning_rate', 'batch_size', 'n_steps', 'n_epochs',
                    'gamma', 'gae_lambda', 'clip_range', 'ent_coef', 'vf_coef',
                    'max_grad_norm', 'buffer_size', 'tau', 'train_freq',
                    'gradient_steps', 'learning_starts', 'policy_delay',
                    'target_policy_noise', 'target_noise_clip']:
            if key in config:
                if key in base_config:
                    base_config[key] = config[key]
        
        if 'policy_kwargs' in config:
            base_config['policy_kwargs'] = config['policy_kwargs']
    
    return base_config


# ==============================================================================
# 训练函数
# ==============================================================================

def train_single_scenario(
    scenario: str,
    algo: str = 'ppo',
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = 42,
    pretrained_model: Optional[str] = None,
    config: Optional[Dict] = None,
    transfer_lr: Optional[float] = None,
    verbose: bool = True,
    progress_bar: bool = False,
) -> tuple[str, str]:
    """
    Train on a single scenario.

    Args:
        scenario: Scenario config path
        algo: Algorithm name ('ppo' or 'sac')
        total_timesteps: Total training timesteps
        n_envs: Number of parallel environments
        seed: Random seed
        pretrained_model: Path to pretrained model for transfer learning
        config: Custom hyperparameter config
        transfer_lr: Learning rate for transfer learning (smaller to protect learned knowledge);
            ignored if ``pretrained_model`` is None.
        verbose: Print training info
        progress_bar: Enable stable-baselines3 progress bar

    Returns:
        Tuple of (results_dir, best_model_path)
    """
    # Get algorithm kwargs
    algo_kwargs = get_algo_kwargs(algo, config)

    # Lower learning rate when fine-tuning from a pretrained checkpoint.
    if pretrained_model and transfer_lr is not None:
        algo_kwargs['learning_rate'] = transfer_lr
    
    # Create results directory with hierarchical structure
    # e.g., path_following/tests/test_path -> results/path_following/tests/test_path_ppo_20251226_xxx
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    scenario_path = Path(scenario)
    scenario_base = scenario_path.name  # 最后一级作为基础名称
    scenario_parent = scenario_path.parent  # 父目录路径保持层级结构
    results_dir = OUTPUT_ROOT / scenario_parent / f'{scenario_base}_{algo}_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = results_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    
    log_dir = results_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    
    # Save configuration
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.dump({
            'scenario': scenario,
            'algo': algo,
            'algo_kwargs': algo_kwargs,
            'total_timesteps': total_timesteps,
            'n_envs': n_envs,
            'seed': seed,
            'pretrained_model': pretrained_model,
        }, f, default_flow_style=False)
    
    if verbose:
        print("=" * 70)
        print(f"训练场景: {scenario}")
        print("=" * 70)
        print(f"算法: {algo.upper()}")
        print(f"总步数: {total_timesteps:,}")
        print(f"并行环境数: {n_envs}")
        print(f"结果目录: {results_dir}")
        if pretrained_model:
            print(f"🔄 迁移学习: 从 {pretrained_model} 加载")
            print(f"   学习率: {algo_kwargs['learning_rate']}")
        print("=" * 70)
    
    # Create environments
    train_env = create_vec_env(scenario, n_envs=n_envs, seed=seed)
    eval_env = create_vec_env(scenario, n_envs=1, seed=seed + 1000)
    train_env, eval_env = maybe_wrap_vec_normalize(
        train_env,
        eval_env,
        config,
        gamma=float(algo_kwargs.get("gamma", 0.99)),
    )
    
    # Create or load model
    algo_class = ALGORITHMS[algo]
    
    if pretrained_model and Path(pretrained_model).exists():
        if verbose:
            print(f"\n🔄 加载预训练模型: {pretrained_model}")
        model = algo_class.load(
            pretrained_model,
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            learning_rate=algo_kwargs['learning_rate'],
        )
    else:
        model = algo_class(
            policy='MlpPolicy',
            env=train_env,
            tensorboard_log=str(log_dir),
            seed=seed,
            verbose=1 if verbose else 0,
            **algo_kwargs
        )
    
    if verbose:
        print(f"\n模型架构:")
        print(model.policy)
        print()
    
    # Setup callbacks
    eval_freq = config.get('eval_freq', 10000) if config else 10000
    save_freq = config.get('save_freq', 50000) if config else 50000
    n_eval_episodes = config.get('n_eval_episodes', 5) if config else 5
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(results_dir),
        log_path=str(log_dir),
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=max(save_freq // n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix=f'{algo}_checkpoint',
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    # Train
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=progress_bar,
        )
    except KeyboardInterrupt:
        print("\n⚠️ 训练被用户中断")
    
    # Save final model
    final_model_path = results_dir / 'final_model'
    model.save(str(final_model_path))
    if isinstance(train_env, VecNormalize):
        train_env.save(str(results_dir / 'vec_normalize.pkl'))
    
    # Determine best model path
    best_model_path = results_dir / 'best_model.zip'
    if not best_model_path.exists():
        best_model_path = final_model_path
    
    # Cleanup
    train_env.close()
    eval_env.close()
    
    if verbose:
        print("\n" + "=" * 70)
        print("训练完成!")
        print(f"最佳模型: {results_dir}/best_model.zip")
        print(f"检查点: {checkpoint_dir}")
        print(f"日志: {log_dir}")
        print("=" * 70)
        
        # 输出后续命令
        print("\n📋 后续操作命令（可直接复制执行）:")
        print("-" * 70)
        
        # TensorBoard 命令
        print(f"\n# 查看训练曲线")
        print(f"tensorboard --logdir {log_dir}")
        
        # 评估命令
        eval_output_dir = RESULT_ROOT / scenario_parent / results_dir.name
        print(f"\n# 评估模型（5个episode，保存图片）")
        print(f"python algorithms/baseline/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 5 \\")
        print(f"    --save-plots \\")
        print(f"    --output-dir {eval_output_dir}")
        
        # 实时渲染评估命令
        print(f"\n# 评估模型（实时渲染）")
        print(f"python algorithms/baseline/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 3 \\")
        print(f"    --render pyvista")
        
        print("-" * 70)
    
    return str(results_dir), str(best_model_path)


# ==============================================================================
# 主函数
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='统一的 DRL 训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练单个场景
  python algorithms/baseline/train.py --scenario path_following/tests/test_path

  # 用 YAML 超参数训练
  python algorithms/baseline/train.py --scenario path_following/default \\
      --config algorithms/baseline/configs/ppo.yaml

  # 从预训练模型继续训练（fine-tune 学习率）
  python algorithms/baseline/train.py --scenario path_following/default \\
      --pretrained results/.../best_model.zip --transfer-lr 1e-4
        """,
    )

    # 场景参数
    parser.add_argument(
        '--scenario', type=str, required=True,
        help='场景配置路径 (e.g., path_following/tests/test_path)'
    )

    # 算法参数
    parser.add_argument(
        '--algo', type=str, default='ppo',
        choices=list(ALGORITHMS.keys()),
        help='强化学习算法 (默认: ppo)'
    )
    parser.add_argument(
        '--config', type=str,
        help='超参数配置文件路径 (YAML)'
    )

    # 训练参数
    parser.add_argument(
        '--timesteps', type=int, default=200_000,
        help='总训练步数 (默认: 200000)'
    )
    parser.add_argument(
        '--n-envs', type=int, default=32,
        help='并行环境数量 (默认: 32, 建议设为 CPU 核数)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子 (默认: 42)'
    )

    # 迁移学习参数
    parser.add_argument(
        '--pretrained', type=str,
        help='预训练模型路径'
    )
    parser.add_argument(
        '--transfer-lr', type=float, default=None,
        help='从 --pretrained 继续训练时的学习率（默认沿用 --config / 默认值）'
    )

    # 其他参数
    parser.add_argument(
        '--progress-bar', action='store_true',
        help='启用 stable-baselines3 进度条（远程 tmux 中默认关闭）'
    )

    args = parser.parse_args()

    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)

    train_single_scenario(
        scenario=args.scenario,
        algo=args.algo,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        pretrained_model=args.pretrained,
        config=config,
        transfer_lr=args.transfer_lr,
        progress_bar=args.progress_bar,
    )


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
from __future__ import annotations

"""
统一的 DRL 训练脚本

功能：
- 支持单场景和场景组训练
- 支持 PPO/SAC/TD3/DDPG 算法
- 支持从预训练模型继续训练
- 支持从 YAML 配置文件加载超参数
- 支持多 GPU 训练配置

Usage:
    # 训练单个场景
    python algorithms/baseline/drl/train.py --scenario terrain_following/default

    # 训练场景组
    python algorithms/baseline/drl/train.py --scenario-group core
    python algorithms/baseline/drl/train.py --scenario-group docking

    # 使用配置文件
    python algorithms/baseline/drl/train.py --scenario-group core --config algorithms/baseline/drl/configs/ppo.yaml

    # 从预训练模型继续训练
    python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_terminal_v2 \\
        --pretrained results/.../best_model.zip

    # 快速测试训练
    python algorithms/baseline/drl/train.py --scenario terrain_following/default \\
        --timesteps 10000 --n-envs 2
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any

import yaml
import numpy as np

# Add project root to path（drl/ 在 algorithms/baseline/ 下，repo root 为 parents[3]）
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

# 产物仍落在 algorithms/baseline/ 下（parents[1]），与 AGENTS.md 的 <method>/output 约定一致。
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / 'output'
RESULT_ROOT = Path(__file__).resolve().parents[1] / 'result'

from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback,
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
# 预定义场景组
# ==============================================================================

SCENARIO_GROUPS = {
    # 当前保留的核心任务预设
    'core': [
        'data_collection/default',
        'depth_tracking/default',
        'docking/default',
        'hover/default',
        'target_tracking/default',
        'terrain_following/default',
        'tidal_nav/default',
        'trajectory_tracking/default',
        'waypoint_nav/default',
    ],
    # Docking SAC smoke / terminal benchmark
    'docking': [
        'docking/benchmarks/sac_easy_v1',
        'docking/benchmarks/sac_terminal_v1',
        'docking/benchmarks/sac_terminal_v2',
    ],
    'terrain_following': [
        'terrain_following/default',
        'terrain_following/benchmarks/complex_no_obstacles',
        'terrain_following/benchmarks/stress_rough_clearance',
    ],
}


# ==============================================================================
# 场景训练步数建议
# ==============================================================================

SCENARIO_TIMESTEPS = {
    'terrain_following/default': 500_000,
    'terrain_following/benchmarks/complex_no_obstacles': 800_000,
    'terrain_following/benchmarks/stress_rough_clearance': 1_200_000,
    'docking/default': 200_000,
    'docking/benchmarks/sac_easy_v1': 200_000,
    'docking/benchmarks/sac_terminal_v1': 150_000,
    'docking/benchmarks/sac_terminal_v2': 150_000,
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


class SaveVecNormalizeCallback(BaseCallback):
    """在 EvalCallback 找到新 best_model 时，同步保存当时的 VecNormalize 统计。

    作为 ``EvalCallback(callback_on_new_best=...)`` 使用：每次刷新 best_model 时，
    把 *当前训练步* 的 ``obs_rms`` / ``ret_rms`` 落盘，确保 ``vec_normalize.pkl``
    与 ``best_model.zip`` 的归一化统计时点严格一致（否则 best_model 配的是训练
    结束时的统计，离线评估会有偏差）。
    """

    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(self.save_path)
            if self.verbose:
                print(f"  [VecNormalize] 已随 best_model 保存统计: {self.save_path}")
        return True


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
    pretrained_lr: Optional[float] = None,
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
        pretrained_lr: Optional learning rate used when loading a pretrained model
        verbose: Print training info
        progress_bar: Enable stable-baselines3 progress bar
    
    Returns:
        Tuple of (results_dir, best_model_path)
    """
    # Get algorithm kwargs
    algo_kwargs = get_algo_kwargs(algo, config)
    
    # Optionally adjust learning rate when continuing from a pretrained model.
    if pretrained_model and pretrained_lr is not None:
        algo_kwargs['learning_rate'] = pretrained_lr
    
    # Create results directory with hierarchical structure
    # e.g., docking/benchmarks/sac_terminal_v2
    #       -> output/docking/benchmarks/sac_terminal_v2_ppo_20251226_xxx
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
    
    # 在刷新 best_model 时同步保存当时的 VecNormalize 统计到 vec_normalize.pkl，
    # 使其与 best_model.zip（evaluate.py 默认评估对象）时点一致。
    save_vecnorm_callback = None
    if isinstance(train_env, VecNormalize):
        save_vecnorm_callback = SaveVecNormalizeCallback(
            str(results_dir / 'vec_normalize.pkl'),
            verbose=1 if verbose else 0,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(results_dir),
        log_path=str(log_dir),
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vecnorm_callback,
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

    # 归一化统计落盘契约：
    #   - vec_normalize.pkl       ↔ best_model.zip（由 SaveVecNormalizeCallback 在
    #                               找到新 best 时写入，时点与 best_model 一致）
    #   - vec_normalize_final.pkl ↔ final_model.zip（训练结束时的最终统计）
    # 若整个训练没有产出 best_model（eval 从未触发/未刷新），best_model_path 会
    # 回退到 final_model，此时把最终统计也写到 vec_normalize.pkl，保证 evaluate.py
    # 默认加载到的统计与被评估的模型一致。
    vec_normalize_path = results_dir / 'vec_normalize.pkl'
    if isinstance(train_env, VecNormalize):
        train_env.save(str(results_dir / 'vec_normalize_final.pkl'))

    # Determine best model path
    best_model_path = results_dir / 'best_model.zip'
    if not best_model_path.exists():
        best_model_path = final_model_path
        if isinstance(train_env, VecNormalize):
            train_env.save(str(vec_normalize_path))
    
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
        print(f"python algorithms/baseline/drl/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 5 \\")
        print(f"    --save-plots \\")
        print(f"    --output-dir {eval_output_dir}")
        
        # 实时渲染评估命令
        print(f"\n# 评估模型（实时渲染）")
        print(f"python algorithms/baseline/drl/evaluate.py \\")
        print(f"    --model {results_dir}/best_model.zip \\")
        print(f"    --scenario {scenario} \\")
        print(f"    --n-episodes 3 \\")
        print(f"    --render pyvista")
        
        print("-" * 70)
    
    return str(results_dir), str(best_model_path)


def train_scenario_group(
    scenario_group: str,
    algo: str = 'ppo',
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = 42,
    config: Optional[Dict] = None,
    use_recommended_timesteps: bool = False,
    continue_on_error: bool = False,
    progress_bar: bool = False,
) -> Dict[str, Dict]:
    """
    Train on a group of scenarios.
    
    Args:
        scenario_group: Name of scenario group
        algo: Algorithm name
        total_timesteps: Default timesteps per scenario
        n_envs: Number of parallel environments
        seed: Random seed
        config: Custom hyperparameter config
        use_recommended_timesteps: Use recommended timesteps for each scenario
        continue_on_error: Continue to next scenario if one fails
        progress_bar: Enable stable-baselines3 progress bar
    
    Returns:
        Dictionary of results for each scenario
    """
    if scenario_group not in SCENARIO_GROUPS:
        print(f"错误: 未知的场景组 '{scenario_group}'")
        print(f"可用的场景组: {list(SCENARIO_GROUPS.keys())}")
        return {}
    
    scenarios = SCENARIO_GROUPS[scenario_group]
    
    print(f"\n{'='*70}")
    print(f"批量训练场景组: {scenario_group}")
    print(f"包含 {len(scenarios)} 个场景")
    if use_recommended_timesteps:
        print(f"📊 使用推荐训练步数")
    print(f"{'='*70}\n")
    
    results = {}
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n\n{'#'*70}")
        print(f"# 场景 {i}/{len(scenarios)}: {scenario}")
        print(f"{'#'*70}\n")
        
        # Determine timesteps
        if use_recommended_timesteps and scenario in SCENARIO_TIMESTEPS:
            scenario_timesteps = SCENARIO_TIMESTEPS[scenario]
        else:
            scenario_timesteps = total_timesteps
        
        try:
            result_dir, best_model = train_single_scenario(
                scenario=scenario,
                algo=algo,
                total_timesteps=scenario_timesteps,
                n_envs=n_envs,
                seed=seed,
                config=config,
                progress_bar=progress_bar,
            )
            results[scenario] = {
                'status': 'success',
                'dir': result_dir,
                'model': best_model,
                'timesteps': scenario_timesteps,
            }
                
        except Exception as e:
            print(f"\n❌ 场景 {scenario} 训练失败: {e}")
            import traceback
            traceback.print_exc()
            results[scenario] = {'status': 'failed', 'error': str(e)}
            if not continue_on_error:
                break
    
    # Print summary
    print(f"\n\n{'='*70}")
    print("训练总结")
    print(f"{'='*70}")
    for scenario, result in results.items():
        status = "✅" if result['status'] == 'success' else "❌"
        print(f"{status} {scenario}: {result['status']}")
        if result['status'] == 'success':
            print(f"   📁 模型: {result.get('model', 'N/A')}")
            print(f"   📊 步数: {result.get('timesteps', 'N/A'):,}")
    
    # 输出评估命令
    print(f"\n📋 评估命令（可直接复制执行）:")
    print("-" * 70)
    
    for scenario, result in results.items():
        if result['status'] == 'success':
            model_path = result.get('model', 'N/A')
            scenario_path = Path(scenario)
            eval_output = f"evaluation_plots/{scenario_path.parent}_{scenario_path.name}"
            print(f"\n# 评估 {scenario}")
            print(f"python algorithms/baseline/drl/evaluate.py \\")
            print(f"    --model {model_path} \\")
            print(f"    --scenario {scenario} \\")
            print(f"    --n-episodes 5 --save-plots \\")
            print(f"    --output-dir {eval_output}")
    
    print("-" * 70)
    print(f"{'='*70}\n")
    
    return results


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
  python algorithms/baseline/drl/train.py --scenario terrain_following/default

  # 训练场景组
  python algorithms/baseline/drl/train.py --scenario-group core

  # 从预训练模型继续训练
  python algorithms/baseline/drl/train.py --scenario docking/benchmarks/sac_terminal_v2 \\
      --pretrained results/.../best_model.zip

可用场景组:
  core              - 当前保留的核心任务 default 预设
  docking           - Docking SAC smoke / terminal benchmark 预设
  terrain_following - Terrain-following v2 main benchmark 预设
        """
    )
    
    # 场景参数
    parser.add_argument(
        '--scenario', type=str,
        help='单个场景配置路径 (e.g., terrain_following/default)'
    )
    parser.add_argument(
        '--scenario-group', type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help='场景组名称'
    )
    
    # 算法参数
    parser.add_argument(
        '--algo', type=str, default=None,
        choices=list(ALGORITHMS.keys()),
        help='强化学习算法 (默认: ppo；config 中 algorithm 字段也可指定)'
    )
    parser.add_argument(
        '--config', type=str,
        help='配置文件路径 (YAML)。可自包含 scenario/algorithm/total_timesteps/'
             'n_envs/seed 及超参；CLI 显式参数优先级更高'
    )
    
    # 训练参数（默认 None，便于区分“用户未传”与“用 config / 内置默认”）
    parser.add_argument(
        '--timesteps', type=int, default=None,
        help='每个场景的总训练步数 (默认: config.total_timesteps 或 200000)'
    )
    parser.add_argument(
        '--n-envs', type=int, default=None,
        help='并行环境数量 (默认: config.n_envs 或 32)'
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='随机种子 (默认: config.seed 或 42)'
    )
    
    # 场景步数参数
    parser.add_argument(
        '--use-recommended-timesteps', action='store_true',
        help='使用每个场景的推荐训练步数'
    )
    
    # 迁移学习参数
    parser.add_argument(
        '--pretrained', type=str,
        help='预训练模型路径'
    )
    parser.add_argument(
        '--pretrained-lr', type=float, default=None,
        help='从预训练模型继续训练时使用的学习率'
    )
    
    # 其他参数
    parser.add_argument(
        '--continue-on-error', action='store_true',
        help='批量训练时，遇到错误继续下一个场景'
    )
    parser.add_argument(
        '--progress-bar', action='store_true',
        help='启用 stable-baselines3 进度条（远程 tmux 中默认关闭）'
    )
    parser.add_argument(
        '--list-scenarios', action='store_true',
        help='列出所有可用场景组'
    )
    
    args = parser.parse_args()
    
    # List scenarios
    if args.list_scenarios:
        print("\n可用的场景组:")
        print("=" * 70)
        for group, scenarios in SCENARIO_GROUPS.items():
            print(f"\n{group}:")
            for s in scenarios:
                timesteps = SCENARIO_TIMESTEPS.get(s, args.timesteps or 200_000)
                print(f"    - {s} ({timesteps:,} 步)")
        print()
        return
    
    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)

    # 解析有效参数：CLI 显式值 > config 字段 > 内置默认。
    cfg = config or {}
    scenario = args.scenario or cfg.get('scenario')
    algo = (args.algo or cfg.get('algorithm') or 'ppo').lower()
    total_timesteps = (
        args.timesteps if args.timesteps is not None
        else int(cfg.get('total_timesteps', 200_000))
    )
    n_envs = (
        args.n_envs if args.n_envs is not None
        else int(cfg.get('n_envs', 32))
    )
    seed = args.seed if args.seed is not None else int(cfg.get('seed', 42))

    # Validate arguments
    if not scenario and not args.scenario_group:
        parser.print_help()
        print("\n错误: 必须指定 --scenario / --scenario-group，或在 --config 中提供 scenario")
        sys.exit(1)
    if algo not in ALGORITHMS:
        print(f"\n错误: 未知算法 '{algo}'，可选: {list(ALGORITHMS.keys())}")
        sys.exit(1)

    # Train
    if args.scenario_group:
        train_scenario_group(
            scenario_group=args.scenario_group,
            algo=algo,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            config=config,
            use_recommended_timesteps=args.use_recommended_timesteps,
            continue_on_error=args.continue_on_error,
            progress_bar=args.progress_bar,
        )
    else:
        train_single_scenario(
            scenario=scenario,
            algo=algo,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            seed=seed,
            pretrained_model=args.pretrained,
            config=config,
            pretrained_lr=args.pretrained_lr,
            progress_bar=args.progress_bar,
        )


if __name__ == '__main__':
    main()

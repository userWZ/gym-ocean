#!/usr/bin/env python3
from __future__ import annotations

"""
统一的 DRL 训练脚本

功能：
- 支持单场景、场景组、课程学习训练
- 支持 PPO/SAC/TD3/DDPG 算法
- 支持模型迁移学习
- 支持从 YAML 配置文件加载超参数
- 支持多 GPU 训练配置

Usage:
    # 训练单个场景
    python algorithms/baseline/train.py --scenario path_following/tests/test_path

    # 训练场景组
    python algorithms/baseline/train.py --scenario-group tests
    python algorithms/baseline/train.py --scenario-group curriculum

    # 课程学习（带模型迁移）
    python algorithms/baseline/train.py --scenario-group curriculum --curriculum-transfer

    # 使用配置文件
    python algorithms/baseline/train.py --scenario-group curriculum --config configs/ppo.yaml

    # 从预训练模型继续训练
    python algorithms/baseline/train.py --scenario path_following/curriculum/intermediate \\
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
from stable_baselines3.common.noise import NormalActionNoise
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
    # 基础测试场景
    'tests': [
        'path_following/tests/test_path',
        'path_following/tests/test_path_current',
        'path_following/tests/test_with_obstacle',
        'path_following/tests/horizontal_wall',
        'path_following/tests/vertical_wall',
    ],
    # 标准课程学习（从简单到复杂）
    'curriculum': [
        'path_following/curriculum/beginner',
        'path_following/curriculum/intermediate',
        'path_following/curriculum/proficient',
        'path_following/curriculum/advanced',
        'path_following/curriculum/expert',
    ],
    # 简化课程（无移动障碍物、无涡流）
    'curriculum_simple': [
        'path_following/curriculum_simple/stage2_complex_path',
        'path_following/curriculum_simple/stage3_static_obstacles',
        'path_following/curriculum_simple/stage4_dense_obstacles',
        'path_following/curriculum_simple/stage5_light_current',
    ],
    # 海底地形跟踪课程
    'terrain_following': [
        'terrain_following/curriculum/stage1_basic',
        'terrain_following/curriculum/stage2_slope',
        'terrain_following/curriculum/stage3_rocky',
        'terrain_following/curriculum/stage4_complex',
        'terrain_following/curriculum/stage5_full',
    ],
}


# ==============================================================================
# 课程学习步数建议
# ==============================================================================

CURRICULUM_TIMESTEPS = {
    # 标准课程
    'path_following/curriculum/beginner': 1_000_000,
    'path_following/curriculum/intermediate': 2_000_000,
    'path_following/curriculum/proficient': 3_000_000,
    'path_following/curriculum/advanced': 5_000_000,
    'path_following/curriculum/expert': 8_000_000,
    # 地形跟踪课程
    'terrain_following/curriculum/stage1_basic': 150_000,
    'terrain_following/curriculum/stage2_slope': 200_000,
    'terrain_following/curriculum/stage3_rocky': 250_000,
    'terrain_following/curriculum/stage4_complex': 300_000,
    'terrain_following/curriculum/stage5_full': 400_000,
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
    'action_noise_std': 0.1,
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
    'action_noise_std': 0.1,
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


def _find_vecnormalize_path(model_path: Optional[str]) -> Optional[Path]:
    """Locate saved VecNormalize statistics near a model checkpoint."""
    if not model_path:
        return None
    model_parent = Path(model_path).parent
    for name in ("vecnormalize.pkl", "vec_normalize.pkl"):
        candidate = model_parent / name
        if candidate.exists():
            return candidate
    return None


def _maybe_wrap_vecnormalize(
    train_env,
    eval_env,
    *,
    use_vec_normalize: bool,
    norm_reward: bool,
    pretrained_model: Optional[str] = None,
):
    """Apply VecNormalize consistently to train/eval envs."""
    if not use_vec_normalize:
        return train_env, eval_env

    stats_path = _find_vecnormalize_path(pretrained_model)
    if stats_path is not None:
        train_env = VecNormalize.load(str(stats_path), train_env)
        train_env.training = True
        train_env.norm_reward = norm_reward

        eval_env = VecNormalize.load(str(stats_path), eval_env)
    else:
        train_env = VecNormalize(
            train_env,
            norm_obs=True,
            norm_reward=norm_reward,
            clip_obs=10.0,
        )
        eval_env = VecNormalize(
            eval_env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
        )

    eval_env.training = False
    eval_env.norm_reward = False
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
                    'target_policy_noise', 'target_noise_clip',
                    'action_noise_std', 'action_noise_mean']:
            if key in config:
                if key in base_config:
                    base_config[key] = config[key]
        
        if 'policy_kwargs' in config:
            base_config['policy_kwargs'] = config['policy_kwargs']
    
    return base_config


def attach_action_noise(algo: str, algo_kwargs: Dict[str, Any], action_space) -> None:
    """为 TD3/DDPG 添加显式探索噪声，并从 SB3 kwargs 中移除配置字段。"""
    noise_std = algo_kwargs.pop('action_noise_std', None)
    noise_mean = algo_kwargs.pop('action_noise_mean', 0.0)
    if algo not in {'td3', 'ddpg'}:
        return
    if noise_std is None:
        return

    action_dim = int(np.prod(action_space.shape))
    mean = np.full(action_dim, float(noise_mean), dtype=np.float32)
    sigma = np.full(action_dim, float(noise_std), dtype=np.float32)
    algo_kwargs['action_noise'] = NormalActionNoise(mean=mean, sigma=sigma)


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
    curriculum_lr: float = 1e-4,
    use_vec_normalize: bool = False,
    norm_reward: bool = True,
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
        curriculum_lr: Learning rate for curriculum transfer (smaller to protect learned knowledge)
        verbose: Print training info
        progress_bar: Enable stable-baselines3 progress bar
    
    Returns:
        Tuple of (results_dir, best_model_path)
    """
    # Get algorithm kwargs
    algo_kwargs = get_algo_kwargs(algo, config)
    
    # Adjust learning rate for curriculum transfer
    if pretrained_model:
        algo_kwargs['learning_rate'] = curriculum_lr
    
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
            'vec_normalize': use_vec_normalize,
            'norm_reward': norm_reward,
        }, f, default_flow_style=False)
    
    if verbose:
        print("=" * 70)
        print(f"训练场景: {scenario}")
        print("=" * 70)
        print(f"算法: {algo.upper()}")
        print(f"总步数: {total_timesteps:,}")
        print(f"并行环境数: {n_envs}")
        if use_vec_normalize:
            print(f"观测归一化: VecNormalize(norm_reward={norm_reward})")
        print(f"结果目录: {results_dir}")
        if pretrained_model:
            print(f"🔄 迁移学习: 从 {pretrained_model} 加载")
            print(f"   学习率: {algo_kwargs['learning_rate']}")
        print("=" * 70)
    
    # Create environments
    train_env = create_vec_env(scenario, n_envs=n_envs, seed=seed)
    eval_env = create_vec_env(scenario, n_envs=1, seed=seed + 1000)
    train_env, eval_env = _maybe_wrap_vecnormalize(
        train_env,
        eval_env,
        use_vec_normalize=use_vec_normalize,
        norm_reward=norm_reward,
        pretrained_model=pretrained_model,
    )
    attach_action_noise(algo, algo_kwargs, train_env.action_space)
    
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
    if use_vec_normalize and isinstance(train_env, VecNormalize):
        train_env.save(str(results_dir / 'vecnormalize.pkl'))
    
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
        if use_vec_normalize:
            print(f"归一化统计: {results_dir}/vecnormalize.pkl")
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
        if use_vec_normalize:
            print(f"    --vec-normalize {results_dir}/vecnormalize.pkl \\")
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


def train_scenario_group(
    scenario_group: str,
    algo: str = 'ppo',
    total_timesteps: int = 200_000,
    n_envs: int = 8,
    seed: int = 42,
    config: Optional[Dict] = None,
    curriculum_transfer: bool = False,
    curriculum_lr: float = 1e-4,
    use_vec_normalize: bool = False,
    norm_reward: bool = True,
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
        curriculum_transfer: Enable model transfer between stages
        curriculum_lr: Learning rate for curriculum transfer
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
    if curriculum_transfer:
        print(f"🎓 课程学习模式: 启用模型迁移")
        print(f"   迁移学习率: {curriculum_lr}")
    if use_recommended_timesteps:
        print(f"📊 使用推荐训练步数")
    print(f"{'='*70}\n")
    
    results = {}
    previous_model_path = None
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n\n{'#'*70}")
        print(f"# 场景 {i}/{len(scenarios)}: {scenario}")
        if curriculum_transfer and previous_model_path:
            print(f"# 🔄 继承自: {Path(previous_model_path).parent.name}")
        print(f"{'#'*70}\n")
        
        # Determine timesteps
        if use_recommended_timesteps and scenario in CURRICULUM_TIMESTEPS:
            scenario_timesteps = CURRICULUM_TIMESTEPS[scenario]
        else:
            scenario_timesteps = total_timesteps
        
        try:
            pretrained = previous_model_path if curriculum_transfer else None
            result_dir, best_model = train_single_scenario(
                scenario=scenario,
                algo=algo,
                total_timesteps=scenario_timesteps,
                n_envs=n_envs,
                seed=seed,
                pretrained_model=pretrained,
                config=config,
                curriculum_lr=curriculum_lr,
                use_vec_normalize=use_vec_normalize,
                norm_reward=norm_reward,
                progress_bar=progress_bar,
            )
            results[scenario] = {
                'status': 'success',
                'dir': result_dir,
                'model': best_model,
                'timesteps': scenario_timesteps,
            }
            
            # Update model path for next stage
            if curriculum_transfer:
                previous_model_path = best_model
                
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
    
    if curriculum_transfer and previous_model_path:
        print(f"\n🎓 课程学习完成!")
        print(f"   最终模型: {previous_model_path}")
    
    # 输出评估命令
    print(f"\n📋 评估命令（可直接复制执行）:")
    print("-" * 70)
    
    for scenario, result in results.items():
        if result['status'] == 'success':
            model_path = result.get('model', 'N/A')
            scenario_path = Path(scenario)
            eval_output = f"evaluation_plots/{scenario_path.parent}_{scenario_path.name}"
            print(f"\n# 评估 {scenario}")
            print(f"python algorithms/baseline/evaluate.py \\")
            print(f"    --model {model_path} \\")
            print(f"    --scenario {scenario} \\")
            if use_vec_normalize:
                print(f"    --vec-normalize {Path(model_path).parent / 'vecnormalize.pkl'} \\")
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
  python algorithms/baseline/train.py --scenario path_following/tests/test_path

  # 训练场景组
  python algorithms/baseline/train.py --scenario-group tests

  # 课程学习（带模型迁移，使用推荐步数）
  python algorithms/baseline/train.py --scenario-group curriculum \\
      --curriculum-transfer --use-recommended-timesteps

  # 地形跟踪课程学习
  python algorithms/baseline/train.py --scenario-group terrain_following \\
      --curriculum-transfer --use-recommended-timesteps

  # 从预训练模型继续训练
  python algorithms/baseline/train.py --scenario path_following/curriculum/intermediate \\
      --pretrained results/.../best_model.zip

可用场景组:
  tests             - 基础测试场景 (5 个)
  curriculum        - 标准课程学习 (5 级)
  curriculum_simple - 简化课程 (无移动障碍物)
  terrain_following - 地形跟踪课程 (5 级)
        """
    )
    
    # 场景参数
    parser.add_argument(
        '--scenario', type=str,
        help='单个场景配置路径 (e.g., path_following/tests/test_path)'
    )
    parser.add_argument(
        '--scenario-group', type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help='场景组名称'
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
        help='每个场景的总训练步数 (默认: 200000)'
    )
    parser.add_argument(
        '--n-envs', type=int, default=32,
        help='并行环境数量 (默认: 32, 建议设为 CPU 核数)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子 (默认: 42)'
    )
    
    # 课程学习参数
    parser.add_argument(
        '--curriculum-transfer', action='store_true',
        help='启用课程学习模型迁移'
    )
    parser.add_argument(
        '--curriculum-lr', type=float, default=1e-4,
        help='课程学习迁移时的学习率 (默认: 1e-4)'
    )
    parser.add_argument(
        '--use-recommended-timesteps', action='store_true',
        help='使用每个场景的推荐训练步数'
    )
    
    # 迁移学习参数
    parser.add_argument(
        '--pretrained', type=str,
        help='预训练模型路径'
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
        '--vec-normalize', action='store_true',
        help='启用 VecNormalize 观测归一化，并保存/加载归一化统计'
    )
    parser.add_argument(
        '--no-norm-reward', action='store_true',
        help='使用 VecNormalize 时不归一化 reward'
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
                timesteps = CURRICULUM_TIMESTEPS.get(s, args.timesteps)
                print(f"    - {s} ({timesteps:,} 步)")
        print()
        return
    
    # Validate arguments
    if not args.scenario and not args.scenario_group:
        parser.print_help()
        print("\n错误: 必须指定 --scenario 或 --scenario-group")
        sys.exit(1)
    
    # Load config if provided
    config = None
    if args.config:
        config = load_config(args.config)
    
    # Train
    if args.scenario_group:
        train_scenario_group(
            scenario_group=args.scenario_group,
            algo=args.algo,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            config=config,
            curriculum_transfer=args.curriculum_transfer,
            curriculum_lr=args.curriculum_lr,
            use_vec_normalize=args.vec_normalize,
            norm_reward=not args.no_norm_reward,
            use_recommended_timesteps=args.use_recommended_timesteps,
            continue_on_error=args.continue_on_error,
            progress_bar=args.progress_bar,
        )
    else:
        train_single_scenario(
            scenario=args.scenario,
            algo=args.algo,
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            pretrained_model=args.pretrained,
            config=config,
            curriculum_lr=args.curriculum_lr,
            use_vec_normalize=args.vec_normalize,
            norm_reward=not args.no_norm_reward,
            progress_bar=args.progress_bar,
        )


if __name__ == '__main__':
    main()

"""
Baseline training script for gym-ocean environments.

Usage:
    python baselines/train.py --task path_following --algo ppo
    python baselines/train.py --task hover --algo sac
    python baselines/train.py --task path_following --algo ppo --total_timesteps 1000000
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean import AUVEnv
from gym_ocean.config import create_env_from_config, list_configs


ALGORITHMS = {
    'ppo': PPO,
    'sac': SAC,
}

TASKS = ['path_following', 'hover', 'trajectory_tracking', 'docking']


def load_config(algo: str) -> dict:
    """Load algorithm configuration from YAML file."""
    config_path = Path(__file__).parent / 'configs' / f'{algo}.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def make_env(task: str = None, config: str = None, seed: int = 0, rank: int = 0):
    """Create a wrapped environment.
    
    Args:
        task: Task name (e.g., 'path_following') - creates basic environment
        config: Config preset path (e.g., 'path_following/tests/reward_test')
        seed: Random seed
        rank: Environment rank for parallel environments
    """
    def _init():
        if config:
            env = create_env_from_config(config)
        else:
            env = AUVEnv(task=task)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def create_vec_env(task: str = None, config: str = None, n_envs: int = 1, seed: int = 0):
    """Create vectorized environment.
    
    Args:
        task: Task name (e.g., 'path_following')
        config: Config preset path (e.g., 'path_following/tests/reward_test')
        n_envs: Number of parallel environments
        seed: Random seed
    """
    if n_envs == 1:
        return DummyVecEnv([make_env(task=task, config=config, seed=seed, rank=0)])
    else:
        return SubprocVecEnv([make_env(task=task, config=config, seed=seed, rank=i) for i in range(n_envs)])


def get_algo_kwargs(config: dict, algo: str) -> dict:
    """Extract algorithm-specific kwargs from config."""
    # Common kwargs
    kwargs = {
        'learning_rate': config.get('learning_rate', 3e-4),
        'gamma': config.get('gamma', 0.99),
        'verbose': 1,
    }

    # Policy kwargs
    if 'policy_kwargs' in config:
        policy_kwargs = config['policy_kwargs']
        if 'net_arch' in policy_kwargs:
            # Convert list format to proper structure
            net_arch = policy_kwargs['net_arch']
            if isinstance(net_arch, dict):
                kwargs['policy_kwargs'] = {'net_arch': net_arch}
            else:
                kwargs['policy_kwargs'] = {'net_arch': net_arch}

    if algo == 'ppo':
        kwargs.update({
            'n_steps': config.get('n_steps', 2048),
            'batch_size': config.get('batch_size', 64),
            'n_epochs': config.get('n_epochs', 10),
            'gae_lambda': config.get('gae_lambda', 0.95),
            'clip_range': config.get('clip_range', 0.2),
            'ent_coef': config.get('ent_coef', 0.0),
            'vf_coef': config.get('vf_coef', 0.5),
            'max_grad_norm': config.get('max_grad_norm', 0.5),
        })
    elif algo == 'sac':
        kwargs.update({
            'buffer_size': config.get('buffer_size', 1000000),
            'learning_starts': config.get('learning_starts', 1000),
            'batch_size': config.get('batch_size', 256),
            'tau': config.get('tau', 0.005),
            'train_freq': config.get('train_freq', 1),
            'gradient_steps': config.get('gradient_steps', 1),
            'ent_coef': config.get('ent_coef', 'auto'),
        })

    return kwargs


def train(args):
    """Main training function."""
    # Load algo config
    algo_config = load_config(args.algo)

    # Override config with command line args
    total_timesteps = args.total_timesteps or algo_config.get('total_timesteps', 500000)
    n_envs = args.n_envs or algo_config.get('n_envs', 8 if args.algo == 'ppo' else 1)
    save_freq = algo_config.get('save_freq', 50000)
    eval_freq = algo_config.get('eval_freq', 10000)
    n_eval_episodes = algo_config.get('n_eval_episodes', 10)

    # Determine task name for results directory
    if args.config:
        task_name = args.config.replace('/', '_')
    else:
        task_name = args.task

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path(__file__).parent / 'results' / f'{task_name}_{args.algo}_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = results_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    log_dir = results_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    # Save config
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.dump({
            'task': args.task,
            'config': args.config,
            'algo': args.algo,
            'total_timesteps': total_timesteps,
            'n_envs': n_envs,
            'seed': args.seed,
            **algo_config
        }, f)

    print("=" * 60)
    if args.config:
        print(f"Training {args.algo.upper()} on config: {args.config}")
    else:
        print(f"Training {args.algo.upper()} on task: {args.task}")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of envs: {n_envs}")
    print(f"Results dir: {results_dir}")
    print("=" * 60)

    # Create environments
    train_env = create_vec_env(task=args.task, config=args.config, n_envs=n_envs, seed=args.seed)
    eval_env = create_vec_env(task=args.task, config=args.config, n_envs=1, seed=args.seed + 1000)

    # Create model
    algo_class = ALGORITHMS[args.algo]
    algo_kwargs = get_algo_kwargs(algo_config, args.algo)

    model = algo_class(
        policy=algo_config.get('policy', 'MlpPolicy'),
        env=train_env,
        tensorboard_log=str(log_dir),
        seed=args.seed,
        **algo_kwargs
    )

    print(f"\nModel architecture:")
    print(model.policy)
    print()

    # Setup callbacks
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
        name_prefix=f'{args.algo}_checkpoint',
        save_replay_buffer=(args.algo == 'sac'),
        save_vecnormalize=True,
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # Train
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    # Save final model
    final_model_path = results_dir / 'final_model'
    model.save(str(final_model_path))
    print(f"\nFinal model saved to: {final_model_path}")

    # Cleanup
    train_env.close()
    eval_env.close()

    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best model: {results_dir}/best_model.zip")
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"Logs: {log_dir}")
    print("=" * 60)

    return str(results_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Train RL baselines for gym-ocean',
        epilog='Example usage:\n'
               '  python baselines/train.py --task path_following --algo ppo\n'
               '  python baselines/train.py --config path_following/tests/reward_test --algo ppo\n',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--task',
        type=str,
        default=None,
        choices=TASKS,
        help='Task to train on (basic mode, ignored if --config is specified)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Config preset path (e.g., path_following/tests/reward_test). Use this for custom configurations.'
    )
    parser.add_argument(
        '--algo',
        type=str,
        required=True,
        choices=list(ALGORITHMS.keys()),
        help='Algorithm to use (ppo or sac)'
    )
    parser.add_argument(
        '--total_timesteps',
        type=int,
        default=None,
        help='Total training timesteps (overrides config)'
    )
    parser.add_argument(
        '--n_envs',
        type=int,
        default=None,
        help='Number of parallel environments (overrides config)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--list-configs',
        action='store_true',
        help='List all available configuration presets and exit'
    )

    args = parser.parse_args()
    
    # Handle --list-configs
    if args.list_configs:
        print("Available configuration presets:")
        print("=" * 60)
        for cfg in list_configs():
            print(f"  {cfg}")
        print("=" * 60)
        return
    
    # Validate arguments
    if not args.task and not args.config:
        parser.error("Either --task or --config must be specified")
    
    train(args)


if __name__ == '__main__':
    main()

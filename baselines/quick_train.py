"""
Quick training script for Curriculum scenarios with recommended timesteps.

This script trains through all curriculum stages with their recommended
timesteps, providing curriculum learning progression from beginner to expert.

Usage:
    # Train all curriculum stages with recommended timesteps
    python baselines/quick_train.py

    # Train a specific stage
    python baselines/quick_train.py --stage beginner
    python baselines/quick_train.py --stage expert

    # Train with more parallel environments
    python baselines/quick_train.py --n_envs 8
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import create_env_from_config


# Curriculum stages with recommended timesteps (x10)
CURRICULUM_STAGES = {
    'beginner': {
        'scenario': 'path_following/curriculum/beginner',
        'timesteps': 1_000_000,
        'description': 'Pure path following',
        'difficulty': 1,
    },
    'intermediate': {
        'scenario': 'path_following/curriculum/intermediate',
        'timesteps': 2_000_000,
        'description': '4 obstacles',
        'difficulty': 2,
    },
    'proficient': {
        'scenario': 'path_following/curriculum/proficient',
        'timesteps': 3_000_000,
        'description': '8 obstacles',
        'difficulty': 3,
    },
    'advanced': {
        'scenario': 'path_following/curriculum/advanced',
        'timesteps': 5_000_000,
        'description': '12 random obstacles',
        'difficulty': 4,
    },
    'expert': {
        'scenario': 'path_following/curriculum/expert',
        'timesteps': 8_000_000,
        'description': 'Obstacles + currents',
        'difficulty': 5,
    },
}


def make_env(scenario: str, seed: int = 0, rank: int = 0):
    """Create environment from scenario config."""
    def _init():
        env = create_env_from_config(scenario)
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


def train_stage(stage_name: str, stage_info: dict, args, load_model: str = None):
    """Train a single curriculum stage."""
    scenario = stage_info['scenario']
    timesteps = stage_info['timesteps']

    # PPO configuration (optimized for 3090 GPU)
    algo_kwargs = {
        'learning_rate': 3e-4,
        'n_steps': 2048,
        'batch_size': 128,     # 3090 显存充足，增大 batch
        'n_epochs': 10,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.2,
        'ent_coef': 0.01,      # 鼓励探索
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'policy_kwargs': {
            'net_arch': {'pi': [256, 256], 'vf': [256, 256]}
        },
        'verbose': 1,
    }

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path(__file__).parent / 'results' / f'curriculum_{stage_name}_ppo_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = results_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    log_dir = results_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    # Save configuration
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.dump({
            'stage': stage_name,
            'scenario': scenario,
            'timesteps': timesteps,
            'description': stage_info['description'],
            'difficulty': stage_info['difficulty'],
            'algo': 'ppo',
            'algo_kwargs': algo_kwargs,
            'n_envs': args.n_envs,
            'seed': args.seed,
            'loaded_from': load_model,
        }, f)

    difficulty_stars = '*' * stage_info['difficulty']
    print("\n" + "=" * 70)
    print(f"Curriculum Stage: {stage_name.upper()}")
    print("=" * 70)
    print(f"Description: {stage_info['description']}")
    print(f"Difficulty: {difficulty_stars}")
    print(f"Scenario: {scenario}")
    print(f"Timesteps: {timesteps:,}")
    print(f"Parallel envs: {args.n_envs}")
    if load_model:
        print(f"Loading from: {load_model}")
    print(f"Results dir: {results_dir}")
    print("=" * 70)

    # Create environments
    train_env = create_vec_env(scenario, n_envs=args.n_envs, seed=args.seed)
    eval_env = create_vec_env(scenario, n_envs=1, seed=args.seed + 1000)

    # Create or load model
    if load_model and Path(load_model).exists():
        print(f"\nLoading model from {load_model}...")
        model = PPO.load(
            load_model,
            env=train_env,
            tensorboard_log=str(log_dir),
        )
        # Update some training parameters if needed
        model.learning_rate = algo_kwargs['learning_rate']
    else:
        model = PPO(
            policy='MlpPolicy',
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
        eval_freq=max(10000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(50000 // args.n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix='ppo_checkpoint',
    )

    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # Train
    try:
        model.learn(
            total_timesteps=timesteps,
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

    print("\n" + "=" * 70)
    print(f"Stage {stage_name} completed!")
    print(f"Best model: {results_dir}/best_model.zip")
    print("=" * 70)

    return str(results_dir / 'best_model.zip')


def quick_train(args):
    """Main training function for curriculum learning."""

    if args.stage:
        # Train single stage
        if args.stage not in CURRICULUM_STAGES:
            print(f"Error: Unknown stage '{args.stage}'")
            print(f"Available stages: {list(CURRICULUM_STAGES.keys())}")
            return

        stage_info = CURRICULUM_STAGES[args.stage]
        train_stage(args.stage, stage_info, args, load_model=args.load_model)
    else:
        # Train all stages progressively
        print("\n" + "#" * 70)
        print("# CURRICULUM LEARNING - Full Progression")
        print("#" * 70)
        print("\nStages to train:")
        total_timesteps = 0
        for name, info in CURRICULUM_STAGES.items():
            stars = '*' * info['difficulty']
            print(f"  {name:15} {stars:5} {info['timesteps']:>10,} steps - {info['description']}")
            total_timesteps += info['timesteps']
        print(f"\nTotal timesteps: {total_timesteps:,}")
        print("#" * 70 + "\n")

        results = {}
        previous_model = args.load_model

        for stage_name, stage_info in CURRICULUM_STAGES.items():
            try:
                print(f"\n\n{'#' * 70}")
                print(f"# Starting stage: {stage_name}")
                print(f"{'#' * 70}\n")

                best_model = train_stage(stage_name, stage_info, args, load_model=previous_model)
                results[stage_name] = {'status': 'success', 'model': best_model}

                # Use this model for next stage (curriculum learning)
                previous_model = best_model

            except Exception as e:
                print(f"\nStage {stage_name} failed: {e}")
                results[stage_name] = {'status': 'failed', 'error': str(e)}
                if not args.continue_on_error:
                    break

        # Print summary
        print("\n\n" + "=" * 70)
        print("CURRICULUM TRAINING SUMMARY")
        print("=" * 70)
        for stage_name, result in results.items():
            status = "[OK]" if result['status'] == 'success' else "[FAIL]"
            print(f"{status} {stage_name}")
        print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Quick training for Curriculum scenarios with recommended timesteps',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Curriculum Stages (with recommended timesteps x10):
  beginner     *       1,000,000 steps - Pure path following
  intermediate **      2,000,000 steps - 4 obstacles
  proficient   ***     3,000,000 steps - 8 obstacles
  advanced     ****    5,000,000 steps - 12 random obstacles
  expert       *****   8,000,000 steps - Obstacles + currents

Examples:
  # Train all stages progressively (total: 19M steps)
  python baselines/quick_train.py

  # Train single stage
  python baselines/quick_train.py --stage beginner
  python baselines/quick_train.py --stage expert

  # Continue training from a previous model
  python baselines/quick_train.py --stage intermediate --load-model results/.../best_model.zip
        """
    )
    parser.add_argument(
        '--stage',
        type=str,
        choices=list(CURRICULUM_STAGES.keys()),
        help='Train a specific stage only (default: train all stages)'
    )
    parser.add_argument(
        '--n_envs',
        type=int,
        default=4,
        help='Number of parallel environments (default: 4)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--load-model',
        type=str,
        default=None,
        help='Path to a pretrained model to continue training from'
    )
    parser.add_argument(
        '--continue-on-error',
        action='store_true',
        help='Continue to next stage if current stage fails'
    )

    args = parser.parse_args()
    quick_train(args)


if __name__ == '__main__':
    main()

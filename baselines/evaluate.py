"""
Evaluation script for trained gym-ocean baselines.

Usage:
    python baselines/evaluate.py --model results/path_following_ppo_xxx/best_model.zip
    python baselines/evaluate.py --model results/path_following_ppo_xxx/best_model.zip --n_episodes 50
    python baselines/evaluate.py --model results/path_following_ppo_xxx/best_model.zip --render
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor

from gym_ocean import AUVEnv


ALGORITHMS = {
    'ppo': PPO,
    'sac': SAC,
}


def load_model(model_path: str):
    """Load a trained model, auto-detecting algorithm type."""
    model_path = Path(model_path)

    # Remove .zip suffix if present (SB3 adds it automatically)
    if model_path.suffix == '.zip':
        model_path = model_path.with_suffix('')

    # Try to find config to determine algorithm
    results_dir = model_path.parent
    config_path = results_dir / 'config.yaml'

    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        algo = config.get('algo', 'ppo')
        task = config.get('task', 'path_following')
    else:
        # Try to infer from directory name
        dir_name = results_dir.name
        algo = 'ppo' if 'ppo' in dir_name.lower() else 'sac'
        task = 'path_following'
        for t in ['path_following', 'hover', 'trajectory_tracking', 'docking']:
            if t in dir_name:
                task = t
                break

    print(f"Detected algorithm: {algo.upper()}")
    print(f"Detected task: {task}")

    algo_class = ALGORITHMS[algo]
    model = algo_class.load(str(model_path))

    return model, task, algo


def evaluate(args):
    """Main evaluation function."""
    print("=" * 60)
    print("Evaluating trained model")
    print("=" * 60)

    # Load model
    model, task, algo = load_model(args.model)

    # Create environment
    env = AUVEnv(task=task)
    env = Monitor(env)

    print(f"Model path: {args.model}")
    print(f"Task: {task}")
    print(f"Algorithm: {algo.upper()}")
    print(f"Episodes: {args.n_episodes}")
    print("=" * 60)

    # Run evaluation
    episode_rewards = []
    episode_lengths = []
    successes = []

    for ep in range(args.n_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1

            if args.render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Check for success (task-specific)
        success = info.get('success', False) or terminated
        successes.append(success)

        if args.verbose:
            status = "SUCCESS" if success else "FAIL"
            print(f"Episode {ep + 1:3d}: reward={episode_reward:8.2f}, "
                  f"length={episode_length:4d}, {status}")

    env.close()

    # Compute statistics
    rewards = np.array(episode_rewards)
    lengths = np.array(episode_lengths)
    success_rate = np.mean(successes) * 100

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Episodes:        {args.n_episodes}")
    print(f"Success Rate:    {success_rate:.1f}%")
    print("-" * 40)
    print(f"Mean Reward:     {rewards.mean():.2f} +/- {rewards.std():.2f}")
    print(f"Min Reward:      {rewards.min():.2f}")
    print(f"Max Reward:      {rewards.max():.2f}")
    print("-" * 40)
    print(f"Mean Length:     {lengths.mean():.1f} +/- {lengths.std():.1f}")
    print(f"Min Length:      {lengths.min()}")
    print(f"Max Length:      {lengths.max()}")
    print("=" * 60)

    # Save results if output path specified
    if args.output:
        output_path = Path(args.output)
        results = {
            'model_path': str(args.model),
            'task': task,
            'algo': algo,
            'n_episodes': args.n_episodes,
            'success_rate': float(success_rate),
            'mean_reward': float(rewards.mean()),
            'std_reward': float(rewards.std()),
            'min_reward': float(rewards.min()),
            'max_reward': float(rewards.max()),
            'mean_length': float(lengths.mean()),
            'std_length': float(lengths.std()),
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths,
            'successes': successes,
        }
        with open(output_path, 'w') as f:
            yaml.dump(results, f)
        print(f"\nResults saved to: {output_path}")

    return {
        'success_rate': success_rate,
        'mean_reward': rewards.mean(),
        'std_reward': rewards.std(),
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained gym-ocean models')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (.zip file)'
    )
    parser.add_argument(
        '--n_episodes',
        type=int,
        default=20,
        help='Number of evaluation episodes'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed for evaluation'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render environment during evaluation'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print per-episode results'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for results (YAML)'
    )

    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()

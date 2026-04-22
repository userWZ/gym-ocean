"""
Evaluation script for classical controllers.

Usage:
    python algorithms/baseline/classical/evaluate.py --task path_following --controller pid
    python algorithms/baseline/classical/evaluate.py --task hover --controller pid --n_episodes 50
    python algorithms/baseline/classical/evaluate.py --task path_following --controller pid --render
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np
import yaml

# Add project root to path
project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

from gym_ocean import PathFollowingEnv, HoverEnv


# Controller registry
CONTROLLERS = {
    'path_following': {
        'pid': 'algorithms.baseline.classical.path_following.pid.PIDController',
        'mpc': 'algorithms.baseline.classical.path_following.mpc.MPCController',
    },
    'hover': {
        'pid': 'algorithms.baseline.classical.hover.pid.PIDController',
        'lqr': 'algorithms.baseline.classical.hover.lqr.LQRController',
    },
}


def get_controller(task: str, controller_name: str, config: Dict[str, Any] = None):
    """Load and instantiate a controller."""
    if task not in CONTROLLERS:
        raise ValueError(f"Unknown task: {task}. Available: {list(CONTROLLERS.keys())}")

    if controller_name not in CONTROLLERS[task]:
        raise ValueError(
            f"Unknown controller '{controller_name}' for task '{task}'. "
            f"Available: {list(CONTROLLERS[task].keys())}"
        )

    # Import controller class
    module_path = CONTROLLERS[task][controller_name]
    module_name, class_name = module_path.rsplit('.', 1)

    import importlib
    module = importlib.import_module(module_name)
    controller_class = getattr(module, class_name)

    # Create instance
    if config is not None:
        return controller_class.from_config(config)
    else:
        return controller_class()


def evaluate(args):
    """Main evaluation function."""
    print("=" * 60)
    print("Classical Controller Evaluation")
    print("=" * 60)

    # Load controller config if provided
    controller_config = None
    if args.config:
        with open(args.config, 'r') as f:
            controller_config = yaml.safe_load(f)

    # Create controller
    controller = get_controller(args.task, args.controller, controller_config)

    # Create environment
    task_env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
    }
    if args.task not in task_env_map:
        raise ValueError(f"Unknown task: {args.task}. Available: {list(task_env_map.keys())}")
    env = task_env_map[args.task]()

    print(f"Task: {args.task}")
    print(f"Controller: {args.controller}")
    print(f"Episodes: {args.n_episodes}")
    print("=" * 60)

    # Run evaluation
    episode_rewards = []
    episode_lengths = []
    successes = []
    task_metrics = []

    for ep in range(args.n_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        controller.reset()

        done = False
        episode_reward = 0
        episode_length = 0
        ep_info = {}

        while not done:
            # Get action from controller
            action = controller.get_action(env)

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1
            ep_info = info

            if args.render:
                env.render()

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Determine success based on task
        success = info.get('task', {}).get('success', False) or terminated
        successes.append(success)

        # Collect task-specific metrics
        metrics = {}
        task_info = info.get('task', {})

        if args.task == 'path_following':
            metrics['cross_track_error'] = task_info.get('cross_track_error', 0.0)
            metrics['path_progress'] = task_info.get('path_progress', 0.0)
        elif args.task == 'hover':
            metrics['position_error'] = task_info.get('position_error', 0.0)
            metrics['stability_progress'] = task_info.get('stability_progress', 0.0)

        task_metrics.append(metrics)

        if args.verbose:
            status = "SUCCESS" if success else "FAIL"
            extra = ""
            if args.task == 'path_following':
                extra = f", CTE={metrics.get('cross_track_error', 0):.2f}"
            elif args.task == 'hover':
                extra = f", pos_err={metrics.get('position_error', 0):.2f}"
            print(f"Episode {ep + 1:3d}: reward={episode_reward:8.2f}, "
                  f"length={episode_length:4d}, {status}{extra}")

    env.close()

    # Compute statistics
    rewards = np.array(episode_rewards)
    lengths = np.array(episode_lengths)
    success_rate = np.mean(successes) * 100

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Task:            {args.task}")
    print(f"Controller:      {args.controller}")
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

    # Task-specific metrics
    if task_metrics:
        print("-" * 40)
        print("Task-specific Metrics:")
        for key in task_metrics[0].keys():
            values = [m[key] for m in task_metrics]
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"  {key}: {mean_val:.3f} +/- {std_val:.3f}")

    print("=" * 60)

    # Save results if output path specified
    if args.output:
        output_path = Path(args.output)
        results = {
            'task': args.task,
            'controller': args.controller,
            'n_episodes': args.n_episodes,
            'success_rate': float(success_rate),
            'mean_reward': float(rewards.mean()),
            'std_reward': float(rewards.std()),
            'min_reward': float(rewards.min()),
            'max_reward': float(rewards.max()),
            'mean_length': float(lengths.mean()),
            'std_length': float(lengths.std()),
            'episode_rewards': [float(r) for r in episode_rewards],
            'episode_lengths': [int(l) for l in episode_lengths],
            'successes': successes,
            'task_metrics': task_metrics,
        }
        with open(output_path, 'w') as f:
            yaml.dump(results, f)
        print(f"\nResults saved to: {output_path}")

    return {
        'success_rate': success_rate,
        'mean_reward': rewards.mean(),
        'std_reward': rewards.std(),
    }


def list_controllers():
    """List available controllers."""
    print("Available controllers:")
    for task, controllers in CONTROLLERS.items():
        print(f"\n  {task}:")
        for name in controllers.keys():
            print(f"    - {name}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate classical controllers for gym-ocean'
    )
    parser.add_argument(
        '--task',
        type=str,
        default='path_following',
        choices=list(CONTROLLERS.keys()),
        help='Task to evaluate on'
    )
    parser.add_argument(
        '--controller',
        type=str,
        default='pid',
        help='Controller type to use'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to controller config YAML'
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
        help='Random seed'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render environment'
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
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available controllers'
    )

    args = parser.parse_args()

    if args.list:
        list_controllers()
        return

    evaluate(args)


if __name__ == '__main__':
    main()

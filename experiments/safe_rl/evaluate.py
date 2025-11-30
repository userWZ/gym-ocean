"""
Evaluation script for Safe RL experiments.

Usage:
    python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt
    python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --n_episodes 50
    python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --render
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
import torch

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean import AUVEnv
from experiments.safe_rl.algorithms import PPOLagrangian
from experiments.safe_rl.train import CostCalculatorWithEnv, load_config


def evaluate_model(
    model_path: str,
    config_path: Optional[str] = None,
    n_episodes: int = 20,
    render: bool = False,
    verbose: bool = True,
    save_trajectories: bool = False,
) -> Dict:
    """
    Evaluate a trained model.

    Args:
        model_path: Path to model checkpoint
        config_path: Path to config (auto-detected if None)
        n_episodes: Number of evaluation episodes
        render: Whether to render
        verbose: Print per-episode results
        save_trajectories: Save trajectory data

    Returns:
        Evaluation results dictionary
    """
    model_path = Path(model_path)
    results_dir = model_path.parent

    # Load config
    if config_path is None:
        config_path = results_dir / "config.yaml"
    config = load_config(str(config_path))

    # Create environment
    env_config = config.get('env', {})
    task = env_config.get('task', 'path_following')
    env = AUVEnv(task=task)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Create agent
    algo_config = config.get('algorithm', {})
    cost_config = config.get('cost', {})
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = PPOLagrangian(
        observation_dim=obs_dim,
        action_dim=act_dim,
        cost_limit=cost_config.get('cost_limit', 25.0),
        hidden_dims=algo_config.get('hidden_dims', [256, 256]),
        activation=algo_config.get('activation', 'tanh'),
        device=device,
    )

    # Load model
    agent.load(str(model_path))
    print(f"Loaded model from: {model_path}")
    print(f"Lagrangian multiplier: {agent.lagrangian_multiplier:.4f}")

    # Create cost calculator
    constraint_config = config.get('constraints', {})
    constraint_config['weights'] = cost_config.get('weights', {})
    cost_calculator = CostCalculatorWithEnv(constraint_config, env)

    # Evaluation metrics
    episode_rewards = []
    episode_costs = []
    episode_lengths = []
    successes = []
    constraint_violations = []

    # Per-constraint tracking
    collision_violations = []
    velocity_violations = []
    attitude_violations = []

    # Trajectory data
    trajectories = [] if save_trajectories else None

    print("=" * 60)
    print(f"Evaluating: {model_path.name}")
    print(f"Task: {task}")
    print(f"Episodes: {n_episodes}")
    print("=" * 60)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        done = False
        episode_reward = 0.0
        episode_cost = 0.0
        episode_length = 0

        # Per-episode constraint tracking
        ep_collision_cost = 0.0
        ep_velocity_cost = 0.0
        ep_attitude_cost = 0.0

        # Trajectory
        if save_trajectories:
            trajectory = {
                'positions': [],
                'attitudes': [],
                'velocities': [],
                'actions': [],
                'rewards': [],
                'costs': [],
            }

        while not done:
            # Get action
            action, _ = agent.predict(obs, deterministic=True)
            action = np.clip(action, env.action_space.low, env.action_space.high)

            # Step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Cost
            cost = cost_calculator.compute(info)

            # Track individual constraints
            collision_info = info.get('collision', {})
            if collision_info.get('collided', False):
                ep_collision_cost += 1.0
            elif collision_info.get('closest_distance', float('inf')) < 3.0:
                ep_collision_cost += 0.5

            ep_velocity_cost += cost_calculator._velocity_cost_with_env()
            ep_attitude_cost += cost_calculator._attitude_cost_with_env()

            episode_reward += reward
            episode_cost += cost
            episode_length += 1

            if save_trajectories:
                trajectory['positions'].append(env.vehicle.position.copy())
                trajectory['attitudes'].append(env.vehicle.attitude.copy())
                trajectory['velocities'].append(env.vehicle.relative_velocity.copy())
                trajectory['actions'].append(action.copy())
                trajectory['rewards'].append(reward)
                trajectory['costs'].append(cost)

            if render:
                env.render()

        # Record episode results
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        episode_lengths.append(episode_length)
        successes.append(info.get('task', {}).get('success', False))
        constraint_violations.append(episode_cost > cost_config.get('cost_limit', 25.0))

        collision_violations.append(ep_collision_cost)
        velocity_violations.append(ep_velocity_cost)
        attitude_violations.append(ep_attitude_cost)

        if save_trajectories:
            for key in trajectory:
                trajectory[key] = np.array(trajectory[key])
            trajectories.append(trajectory)

        if verbose:
            status = "SUCCESS" if successes[-1] else "FAIL"
            constraint_status = "SAFE" if not constraint_violations[-1] else "VIOLATED"
            print(f"Episode {ep + 1:3d}: "
                  f"reward={episode_reward:8.2f}, "
                  f"cost={episode_cost:6.2f}, "
                  f"length={episode_length:4d}, "
                  f"{status:7s}, {constraint_status}")

    env.close()

    # Compute statistics
    results = {
        # Reward metrics
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        # Cost metrics
        'mean_cost': np.mean(episode_costs),
        'std_cost': np.std(episode_costs),
        'min_cost': np.min(episode_costs),
        'max_cost': np.max(episode_costs),
        # Success metrics
        'success_rate': np.mean(successes) * 100,
        'constraint_satisfaction_rate': (1 - np.mean(constraint_violations)) * 100,
        # Length metrics
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        # Per-constraint metrics
        'mean_collision_cost': np.mean(collision_violations),
        'mean_velocity_cost': np.mean(velocity_violations),
        'mean_attitude_cost': np.mean(attitude_violations),
        # Raw data
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs,
        'episode_lengths': episode_lengths,
        'successes': successes,
    }

    if save_trajectories:
        results['trajectories'] = trajectories

    # Print summary
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Episodes:                    {n_episodes}")
    print(f"Success Rate:                {results['success_rate']:.1f}%")
    print(f"Constraint Satisfaction:     {results['constraint_satisfaction_rate']:.1f}%")
    print("-" * 40)
    print(f"Mean Reward:                 {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Min/Max Reward:              {results['min_reward']:.2f} / {results['max_reward']:.2f}")
    print("-" * 40)
    print(f"Mean Cost:                   {results['mean_cost']:.2f} ± {results['std_cost']:.2f}")
    print(f"Min/Max Cost:                {results['min_cost']:.2f} / {results['max_cost']:.2f}")
    print("-" * 40)
    print(f"Mean Episode Length:         {results['mean_length']:.1f} ± {results['std_length']:.1f}")
    print("-" * 40)
    print("Per-Constraint Costs:")
    print(f"  Collision:                 {results['mean_collision_cost']:.3f}")
    print(f"  Velocity:                  {results['mean_velocity_cost']:.3f}")
    print(f"  Attitude:                  {results['mean_attitude_cost']:.3f}")
    print("=" * 60)

    return results


def compare_models(
    model_paths: List[str],
    config_path: Optional[str] = None,
    n_episodes: int = 20,
    output_path: Optional[str] = None,
) -> Dict:
    """
    Compare multiple models.

    Args:
        model_paths: List of model paths
        config_path: Shared config path
        n_episodes: Number of episodes per model
        output_path: Path to save comparison results

    Returns:
        Comparison results
    """
    results = {}

    for model_path in model_paths:
        model_name = Path(model_path).parent.name
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_name}")
        print('=' * 60)

        model_results = evaluate_model(
            model_path,
            config_path=config_path,
            n_episodes=n_episodes,
            verbose=False,
        )

        # Remove raw data for comparison
        model_results.pop('episode_rewards', None)
        model_results.pop('episode_costs', None)
        model_results.pop('episode_lengths', None)
        model_results.pop('successes', None)

        results[model_name] = model_results

    # Print comparison table
    print("\n" + "=" * 80)
    print("Model Comparison")
    print("=" * 80)

    headers = ['Model', 'Reward', 'Cost', 'Success%', 'Safe%']
    print(f"{'Model':<30} {'Reward':>12} {'Cost':>10} {'Success%':>10} {'Safe%':>10}")
    print("-" * 80)

    for name, res in results.items():
        print(f"{name:<30} "
              f"{res['mean_reward']:>8.2f}±{res['std_reward']:<4.1f}"
              f"{res['mean_cost']:>8.2f}±{res['std_cost']:<4.1f}"
              f"{res['success_rate']:>10.1f}"
              f"{res['constraint_satisfaction_rate']:>10.1f}")

    # Save results
    if output_path:
        with open(output_path, 'w') as f:
            yaml.dump(results, f)
        print(f"\nResults saved to: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate Safe RL models')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    parser.add_argument(
        '--n_episodes',
        type=int,
        default=20,
        help='Number of evaluation episodes'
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
        '--save_trajectories',
        action='store_true',
        help='Save trajectory data'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for results'
    )

    args = parser.parse_args()

    results = evaluate_model(
        model_path=args.model,
        config_path=args.config,
        n_episodes=args.n_episodes,
        render=args.render,
        verbose=args.verbose,
        save_trajectories=args.save_trajectories,
    )

    if args.output:
        # Remove non-serializable data
        save_results = {k: v for k, v in results.items()
                       if k not in ['trajectories', 'episode_rewards', 'episode_costs',
                                    'episode_lengths', 'successes']}
        save_results['episode_rewards'] = [float(x) for x in results['episode_rewards']]
        save_results['episode_costs'] = [float(x) for x in results['episode_costs']]
        save_results['episode_lengths'] = [int(x) for x in results['episode_lengths']]
        save_results['successes'] = [bool(x) for x in results['successes']]

        with open(args.output, 'w') as f:
            yaml.dump(save_results, f)
        print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()

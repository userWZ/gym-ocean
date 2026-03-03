#!/usr/bin/env python3
"""
Detailed analysis of AR-PPO gate behavior across tasks.

This script loads trained AR-PPO models and runs evaluation episodes,
recording gate values at each step along with environmental state.
The resulting data enables:
  1. Gate value vs time/progress plots
  2. Gate value vs environmental disturbance (current strength)
  3. Gate value vs task-specific metrics (distance, error, etc.)
  4. Phase-dependent gating behavior analysis

Usage:
    python residual_rl/analyze_gating.py
    python residual_rl/analyze_gating.py --task path_following --difficulty moderate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv, TrajectoryTrackingEnv, DockingEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl


TASKS = {
    'path_following': {
        'env_cls': PathFollowingEnv,
        'baseline': 'pid',
        'configs': {
            'calm': 'residual_rl/pf_calm',
            'moderate': 'residual_rl/pf_moderate',
            'rough': 'residual_rl/pf_rough',
        },
    },
    'trajectory_tracking': {
        'env_cls': TrajectoryTrackingEnv,
        'baseline': 'trajectory_tracking',
        'configs': {
            'calm': 'residual_rl/tt_calm',
            'moderate': 'residual_rl/tt_moderate',
            'rough': 'residual_rl/tt_rough',
        },
    },
    'docking': {
        'env_cls': DockingEnv,
        'baseline': 'docking_pid',
        'configs': {
            'calm': 'residual_rl/dock_calm',
            'moderate': 'residual_rl/dock_moderate',
            'rough': 'residual_rl/dock_rough',
        },
    },
}


def collect_gate_trajectory(task: str, difficulty: str,
                            model_path: Path,
                            n_episodes: int = 20) -> List[Dict]:
    """Run AR-PPO and collect per-step gate values with state info."""
    from stable_baselines3 import PPO

    task_info = TASKS[task]
    config_name = task_info['configs'][difficulty]
    env_cls = task_info['env_cls']
    baseline = task_info['baseline']

    model = PPO.load(str(model_path))

    all_trajectories = []

    for ep in range(n_episodes):
        cfg = Config.from_yaml(config_name)
        env = env_cls(env_config=cfg)
        env = wrap_residual_rl(
            env, baseline_name=baseline, mode='adaptive', augment_obs=True
        )

        obs, info = env.reset(seed=ep * 37)

        trajectory = {
            'episode': ep,
            'gate_values': [],
            'timesteps': [],
            'positions': [],
            'velocities': [],
            'residual_norms': [],
            'rewards': [],
        }

        step = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            trajectory['gate_values'].append(
                float(info.get('gate_value', 0.0)))
            trajectory['timesteps'].append(step)
            trajectory['residual_norms'].append(
                float(info.get('residual_norm', 0.0)))
            trajectory['rewards'].append(float(reward))

            vehicle = env.unwrapped.vehicle
            trajectory['positions'].append(vehicle.position.tolist())
            trajectory['velocities'].append(
                float(np.linalg.norm(vehicle.relative_velocity[:3])))

            step += 1

        trajectory['total_reward'] = sum(trajectory['rewards'])
        trajectory['success'] = bool(terminated)
        trajectory['length'] = step
        all_trajectories.append(trajectory)
        env.close()

    return all_trajectories


def plot_gate_over_time(trajectories: List[Dict], task: str,
                        difficulty: str, output_dir: Path):
    """Plot gate values over episode time for multiple episodes."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1 = axes[0]
    for traj in trajectories[:5]:
        t = traj['timesteps']
        g = traj['gate_values']
        label = f"ep{traj['episode']} (r={traj['total_reward']:.0f})"
        ax1.plot(t, g, alpha=0.7, label=label)
    ax1.set_ylabel('Gate Value g(s)')
    ax1.set_title(f'{task} / {difficulty} — Gate Value Over Time')
    ax1.legend(fontsize=7, loc='upper right')
    ax1.set_ylim(-0.05, 1.05)

    ax2 = axes[1]
    for traj in trajectories[:5]:
        t = traj['timesteps']
        r = traj['rewards']
        ax2.plot(t, r, alpha=0.5)
    ax2.set_ylabel('Step Reward')
    ax2.set_xlabel('Step')

    plt.tight_layout()
    plt.savefig(output_dir / f'gate_over_time_{task}_{difficulty}.png', dpi=150)
    plt.close()


def plot_cross_task_gate_comparison(all_data: Dict, output_dir: Path):
    """Compare gate distributions across tasks (core paper figure)."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    task_labels = {
        'path_following': 'Path Following',
        'trajectory_tracking': 'Trajectory Tracking',
        'docking': 'Docking',
    }
    diff_colors = {'calm': '#2196F3', 'moderate': '#FF9800', 'rough': '#F44336'}

    for task_idx, task in enumerate(['path_following', 'trajectory_tracking', 'docking']):
        ax = axes[task_idx]

        for diff in ['calm', 'moderate', 'rough']:
            key = f'{task}_{diff}'
            if key not in all_data:
                continue

            all_gates = []
            for traj in all_data[key]:
                all_gates.extend(traj['gate_values'])

            if all_gates:
                ax.hist(all_gates, bins=50, alpha=0.5,
                        label=diff.capitalize(),
                        color=diff_colors[diff], density=True)

        ax.set_xlabel('Gate Value g(s)')
        ax.set_ylabel('Density')
        ax.set_title(task_labels.get(task, task))
        ax.legend()
        ax.set_xlim(0, 1)

    plt.tight_layout()
    plt.savefig(output_dir / 'cross_task_gate_comparison.png', dpi=150)
    plt.savefig(output_dir / 'cross_task_gate_comparison.pdf')
    plt.close()
    print("Saved cross_task_gate_comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', nargs='+', default=None)
    parser.add_argument('--difficulty', nargs='+', default=None)
    parser.add_argument('--results-dir', default='results/residual_rl_paper')
    parser.add_argument('--n-episodes', type=int, default=20)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = results_dir / 'gate_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = args.task or ['path_following', 'trajectory_tracking', 'docking']
    difficulties = args.difficulty or ['calm', 'moderate', 'rough']

    all_data = {}

    for task in tasks:
        for diff in difficulties:
            model_path = (results_dir / task / diff / 'ar_ppo' /
                          'best_model' / 'best_model.zip')
            if not model_path.exists():
                model_path = (results_dir / task / diff / 'ar_ppo' /
                              'final_model.zip')
            if not model_path.exists():
                print(f"No AR-PPO model found for {task}/{diff}")
                continue

            print(f"Analyzing {task}/{diff}...")
            trajectories = collect_gate_trajectory(
                task, diff, model_path, args.n_episodes
            )

            key = f'{task}_{diff}'
            all_data[key] = trajectories

            with open(output_dir / f'{key}_trajectories.json', 'w') as f:
                json.dump(trajectories, f)

            plot_gate_over_time(trajectories, task, diff, output_dir)

            gate_means = [traj['total_reward'] for traj in trajectories]
            gate_vals = []
            for t in trajectories:
                gate_vals.extend(t['gate_values'])
            print(f"  Mean gate: {np.mean(gate_vals):.4f}, "
                  f"Std: {np.std(gate_vals):.4f}, "
                  f"Mean reward: {np.mean(gate_means):.1f}")

    if all_data:
        plot_cross_task_gate_comparison(all_data, output_dir)


if __name__ == '__main__':
    main()

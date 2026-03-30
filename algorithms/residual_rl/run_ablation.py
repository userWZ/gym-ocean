#!/usr/bin/env python3
"""
Ablation experiments for the Residual RL paper.

Experiments:
  1. Residual scale sensitivity (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
  2. Observation augmentation (with/without baseline action in obs)
  3. Gating vs fixed scale comparison
  4. PID quality ablation (good PID vs degraded PID)
  5. Robustness test (train calm, test rough)

Usage:
    python residual_rl/run_ablation.py --experiment scale_sensitivity
    python residual_rl/run_ablation.py --experiment obs_augmentation
    python residual_rl/run_ablation.py --experiment robustness
    python residual_rl/run_ablation.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_scale_sensitivity(task: str = 'path_following',
                          difficulty: str = 'moderate',
                          quick: bool = False):
    """Test different residual scales: 0.1, 0.2, 0.3, 0.5, 0.7, 1.0."""
    from run_paper_experiments import train_residual, evaluate_trained_model, TASKS

    task_info = TASKS[task]
    config_name = task_info['configs'][difficulty]
    baseline = task_info['baseline']
    timesteps = 100_000 if quick else 500_000
    n_eval = 10 if quick else 30

    scales = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    results = []

    for scale in scales:
        print(f"\n{'='*50}")
        print(f"  Scale = {scale}")
        print(f"{'='*50}")

        output_dir = Path(f'results/residual_rl_paper/ablation/scale/{task}_{difficulty}_s{scale}')

        model_path = train_residual(
            task, config_name, baseline, 'additive',
            timesteps, output_dir, scale=scale
        )

        summary = evaluate_trained_model(
            task, config_name, model_path, baseline, 'additive',
            f'Res-PPO-s{scale}', n_eval, output_dir, scale=scale
        )
        summary['scale'] = scale
        results.append(summary)

    output_file = Path(f'results/residual_rl_paper/ablation/scale_sensitivity_{task}_{difficulty}.json')
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'Scale':<8} {'Reward':>12} {'Success':>10}")
    print("-" * 35)
    for r in results:
        print(f"{r['scale']:<8} {r['reward_mean']:>12.1f} {r['success_rate']:>9.1%}")


def run_obs_augmentation(task: str = 'path_following',
                         difficulty: str = 'moderate',
                         quick: bool = False):
    """Compare with/without baseline action in observation."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, TrajectoryTrackingEnv, DockingEnv
    from gym_ocean.envs.wrappers.residual import wrap_residual_rl
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, CallbackList
    from stable_baselines3.common.utils import set_random_seed

    TASKS_LOCAL = {
        'path_following': (PathFollowingEnv, 'pid'),
        'trajectory_tracking': (TrajectoryTrackingEnv, 'trajectory_tracking'),
        'docking': (DockingEnv, 'docking_pid'),
    }

    env_cls, baseline = TASKS_LOCAL[task]
    config_map = {
        'path_following': {'calm': 'residual_rl/pf_calm', 'moderate': 'residual_rl/pf_moderate', 'rough': 'residual_rl/pf_rough'},
        'trajectory_tracking': {'calm': 'residual_rl/tt_calm', 'moderate': 'residual_rl/tt_moderate', 'rough': 'residual_rl/tt_rough'},
        'docking': {'calm': 'residual_rl/dock_calm', 'moderate': 'residual_rl/dock_moderate', 'rough': 'residual_rl/dock_rough'},
    }
    config_name = config_map[task][difficulty]
    timesteps = 100_000 if quick else 500_000

    results = []
    for augment in [True, False]:
        label = 'aug' if augment else 'noaug'
        print(f"\n  augment_obs={augment}")

        output_dir = Path(f'results/residual_rl_paper/ablation/obs_aug/{task}_{difficulty}_{label}')
        output_dir.mkdir(parents=True, exist_ok=True)

        def make_env(rank):
            def _init():
                cfg = Config.from_yaml(config_name)
                env = env_cls(env_config=cfg)
                env = wrap_residual_rl(
                    env, baseline_name=baseline, residual_scale=0.3,
                    augment_obs=augment, mode='additive'
                )
                env = Monitor(env)
                env.reset(seed=42 + rank)
                return env
            set_random_seed(42 + rank)
            return _init

        train_env = SubprocVecEnv([make_env(i) for i in range(4)])
        eval_env = DummyVecEnv([make_env(1000)])

        model = PPO(
            'MlpPolicy', train_env,
            learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=0, seed=42,
        )

        eval_callback = EvalCallback(
            eval_env, best_model_save_path=str(output_dir / 'best_model'),
            log_path=str(output_dir / 'eval_logs'),
            eval_freq=max(timesteps // 80, 2500), n_eval_episodes=10,
        )

        model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=True)
        model.save(str(output_dir / 'final_model'))
        train_env.close()
        eval_env.close()

        eval_data = np.load(output_dir / 'eval_logs' / 'evaluations.npz')
        final_reward = float(np.mean(eval_data['results'][-1]))

        results.append({
            'augment_obs': augment,
            'final_reward': final_reward,
        })

    output_file = Path(f'results/residual_rl_paper/ablation/obs_augmentation_{task}_{difficulty}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  With augmentation: {results[0]['final_reward']:.1f}")
    print(f"  Without augmentation: {results[1]['final_reward']:.1f}")


def run_robustness_test(quick: bool = False):
    """Train on calm, evaluate on moderate and rough (generalization test)."""
    from run_paper_experiments import (
        train_residual, evaluate_trained_model, TASKS
    )

    n_eval = 10 if quick else 30
    results = []

    for task in ['path_following', 'trajectory_tracking', 'docking']:
        task_info = TASKS[task]
        baseline = task_info['baseline']
        timesteps = 100_000 if quick else 500_000

        for method_name, mode in [('Res-PPO', 'additive'), ('AR-PPO', 'adaptive')]:
            train_config = task_info['configs']['calm']
            train_dir = Path(f'results/residual_rl_paper/ablation/robustness/{task}_{mode}_train_calm')

            model_path = train_residual(
                task, train_config, baseline, mode,
                timesteps, train_dir
            )

            for test_diff in ['calm', 'moderate', 'rough']:
                test_config = task_info['configs'][test_diff]
                eval_dir = Path(f'results/residual_rl_paper/ablation/robustness/{task}_{mode}_test_{test_diff}')

                summary = evaluate_trained_model(
                    task, test_config, model_path, baseline, mode,
                    f'{method_name}_train_calm', n_eval, eval_dir
                )
                summary['train_difficulty'] = 'calm'
                summary['test_difficulty'] = test_diff
                results.append(summary)

    output_file = Path('results/residual_rl_paper/ablation/robustness_results.json')
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'Method':<20} {'Task':<20} {'Train':>6} {'Test':>6} {'Reward':>10} {'Success':>10}")
    print("-" * 80)
    for r in results:
        print(f"{r['method']:<20} {r['task']:<20} {r['train_difficulty']:>6} "
              f"{r['test_difficulty']:>6} {r['reward_mean']:>10.1f} {r['success_rate']:>9.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment',
                        choices=['scale_sensitivity', 'obs_augmentation', 'robustness'],
                        default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--task', default='path_following')
    parser.add_argument('--difficulty', default='moderate')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.all or args.experiment == 'scale_sensitivity':
        run_scale_sensitivity(args.task, args.difficulty, args.quick)

    if args.all or args.experiment == 'obs_augmentation':
        run_obs_augmentation(args.task, args.difficulty, args.quick)

    if args.all or args.experiment == 'robustness':
        run_robustness_test(args.quick)


if __name__ == '__main__':
    main()

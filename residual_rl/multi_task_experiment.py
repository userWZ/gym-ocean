#!/usr/bin/env python3
"""
Multi-Task Experiment: PID vs Pure PPO vs Res-PPO on all 4 tasks.

Trains each method for 200K steps on PathFollowing, Hover,
TrajectoryTracking, and Docking, then evaluates 50 episodes each.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config
from gym_ocean.envs import (
    PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv,
)
from gym_ocean.envs.wrappers.residual import wrap_residual_rl, create_baseline_controller

TASKS = {
    'path_following': {
        'env_cls': PathFollowingEnv,
        'config': 'path_following/curriculum/intermediate',
        'controller': 'pid',
    },
    'hover': {
        'env_cls': HoverEnv,
        'config': 'hover/benchmarks/hover_stability',
        'controller': 'hover_pid',
    },
    'trajectory_tracking': {
        'env_cls': TrajectoryTrackingEnv,
        'config': 'trajectory_tracking/default',
        'controller': 'trajectory_tracking',
    },
    'docking': {
        'env_cls': DockingEnv,
        'config': 'docking/default',
        'controller': 'docking_pid',
    },
}


def make_env(task_name, seed, rank, log_dir=None, residual=False, scale=0.3):
    """Factory for creating environments."""
    task = TASKS[task_name]

    def _init():
        config = Config.from_yaml(task['config'])
        env = task['env_cls'](env_config=config)
        if residual:
            env = wrap_residual_rl(
                env, baseline_name=task['controller'],
                residual_scale=scale, augment_obs=True, mode='additive',
            )
        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def train_ppo(task_name, output_dir, seed, timesteps, n_envs, residual=False, scale=0.3):
    """Train PPO on a given task."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_dir = str(out / 'logs')
    Path(log_dir).mkdir(exist_ok=True)

    train_env = SubprocVecEnv([
        make_env(task_name, seed, i, log_dir, residual=residual, scale=scale)
        for i in range(n_envs)
    ]) if n_envs > 1 else DummyVecEnv([
        make_env(task_name, seed, 0, log_dir, residual=residual, scale=scale)
    ])

    eval_env = DummyVecEnv([
        make_env(task_name, seed + 100, 0, residual=residual, scale=scale)
    ])

    eval_cb = EvalCallback(
        eval_env, best_model_save_path=str(out / 'best'),
        log_path=str(out / 'eval_logs'),
        eval_freq=max(timesteps // 20, 2500),
        n_eval_episodes=10, deterministic=True, verbose=0,
    )

    t0 = time.time()
    model = PPO(
        'MlpPolicy', train_env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=0, seed=seed,
    )
    model.learn(total_timesteps=timesteps, callback=eval_cb, progress_bar=True)
    elapsed = time.time() - t0

    model.save(str(out / 'final_model'))
    train_env.close()
    eval_env.close()
    return elapsed


def evaluate(task_name, model_path=None, residual=False, scale=0.3,
             n_episodes=50, use_pid=False):
    """Evaluate a method on a task."""
    task = TASKS[task_name]
    config = Config.from_yaml(task['config'])
    env = task['env_cls'](env_config=config)

    if residual and not use_pid:
        env = wrap_residual_rl(
            env, baseline_name=task['controller'],
            residual_scale=scale, augment_obs=True, mode='additive',
        )

    model = None
    ctrl = None
    if use_pid:
        ctrl = create_baseline_controller(task['controller'])
    elif model_path:
        model = PPO.load(str(model_path))

    rets, lens = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=3000 + ep)
        if ctrl:
            ctrl.reset()
        done, r_sum, length = False, 0.0, 0
        while not done:
            if ctrl:
                a = ctrl.compute_action(env)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            r_sum += r
            length += 1
            done = term or trunc
        rets.append(r_sum)
        lens.append(length)

    env.close()
    return rets, lens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=200_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-episodes', type=int, default=50)
    parser.add_argument('--tasks', nargs='+',
                        default=['path_following', 'hover', 'trajectory_tracking', 'docking'])
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip training, only evaluate existing models')
    args = parser.parse_args()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_dir = Path(f'results/residual_rl/multi_task_{ts}')
    base_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MULTI-TASK EXPERIMENT: PID vs Pure PPO vs Res-PPO")
    print(f"  Timesteps: {args.timesteps:,}")
    print(f"  Tasks:     {args.tasks}")
    print(f"  Output:    {base_dir}")
    print("=" * 70)

    all_results = {}
    train_times = {}

    for task_name in args.tasks:
        task_info = TASKS[task_name]
        print(f"\n{'━' * 70}")
        print(f"  TASK: {task_name}")
        print(f"  Config: {task_info['config']}")
        print(f"  Controller: {task_info['controller']}")
        print(f"{'━' * 70}")

        task_dir = base_dir / task_name

        if not args.skip_training:
            # Train Pure PPO
            print(f"\n  [Train] Pure PPO on {task_name}...")
            t_pure = train_ppo(
                task_name, task_dir / 'pure_ppo',
                args.seed, args.timesteps, args.n_envs,
                residual=False,
            )
            train_times[f'{task_name}/pure_ppo'] = t_pure
            print(f"  Done in {t_pure:.0f}s")

            # Train Res-PPO
            print(f"\n  [Train] Res-PPO on {task_name}...")
            t_res = train_ppo(
                task_name, task_dir / 'res_ppo',
                args.seed, args.timesteps, args.n_envs,
                residual=True, scale=0.3,
            )
            train_times[f'{task_name}/res_ppo'] = t_res
            print(f"  Done in {t_res:.0f}s")

        # Evaluate
        print(f"\n  [Eval] {task_name}...")

        pid_r, pid_l = evaluate(task_name, use_pid=True, n_episodes=args.eval_episodes)

        pure_model = task_dir / 'pure_ppo' / 'best' / 'best_model'
        pure_r, pure_l = evaluate(
            task_name, model_path=pure_model, residual=False,
            n_episodes=args.eval_episodes,
        )

        res_model = task_dir / 'res_ppo' / 'best' / 'best_model'
        res_r, res_l = evaluate(
            task_name, model_path=res_model, residual=True,
            n_episodes=args.eval_episodes,
        )

        all_results[task_name] = {
            'pid': {'returns': pid_r, 'lengths': pid_l},
            'pure_ppo': {'returns': pure_r, 'lengths': pure_l},
            'res_ppo': {'returns': res_r, 'lengths': res_l},
        }

        # Per-task summary
        pid_mean = np.mean(pid_r)
        print(f"\n  {'Method':<20} {'Return':>15} {'Length':>10} {'vs PID':>10}")
        print(f"  {'-' * 55}")
        for method, r, l in [
            ('PID', pid_r, pid_l),
            ('Pure PPO', pure_r, pure_l),
            ('Res-PPO', res_r, res_l),
        ]:
            mean_r = np.mean(r)
            improv = (mean_r - pid_mean) / abs(pid_mean) * 100 if pid_mean != 0 else 0
            print(f"  {method:<20} {mean_r:>8.1f}±{np.std(r):<5.1f} {np.mean(l):>8.0f} {improv:>+8.1f}%")

    # Global summary
    print(f"\n{'=' * 70}")
    print("GLOBAL SUMMARY")
    print(f"{'=' * 70}")
    print(f"\n{'Task':<20} {'PID':>12} {'Pure PPO':>12} {'Res-PPO':>12} {'Improv%':>10}")
    print("-" * 66)
    for task_name, res in all_results.items():
        pid_m = np.mean(res['pid']['returns'])
        pure_m = np.mean(res['pure_ppo']['returns'])
        res_m = np.mean(res['res_ppo']['returns'])
        improv = (res_m - pid_m) / abs(pid_m) * 100 if pid_m != 0 else 0
        print(f"{task_name:<20} {pid_m:>10.1f} {pure_m:>12.1f} {res_m:>12.1f} {improv:>+8.1f}%")

    # Save results
    save_data = {}
    for task_name, res in all_results.items():
        for method, data in res.items():
            save_data[f'{task_name}_{method}_returns'] = data['returns']
            save_data[f'{task_name}_{method}_lengths'] = data['lengths']
    np.savez(str(base_dir / 'results.npz'), **save_data)

    summary = {
        'timestamp': ts,
        'timesteps': args.timesteps,
        'seed': args.seed,
        'train_times': train_times,
        'results': {
            task: {
                method: {
                    'mean_return': float(np.mean(data['returns'])),
                    'std_return': float(np.std(data['returns'])),
                    'mean_length': float(np.mean(data['lengths'])),
                }
                for method, data in res.items()
            }
            for task, res in all_results.items()
        },
    }
    with open(base_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {base_dir}")


if __name__ == '__main__':
    main()

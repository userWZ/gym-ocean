#!/usr/bin/env python3
"""
Evaluate and compare PID / pure-RL / residual-RL controllers.

Runs each method for N episodes, collects metrics, and prints a
summary table. Optionally saves per-episode CSVs for further analysis.

Usage:
    # Evaluate residual model vs PID baseline
    python residual_rl/evaluate_residual.py \\
        --task terrain_following \\
        --config terrain_following/curriculum/stage3_rocky \\
        --residual-model results/residual_rl/.../best_model.zip \\
        --episodes 100

    # Also compare against pure RL
    python residual_rl/evaluate_residual.py \\
        --residual-model results/.../best_model.zip \\
        --pure-rl-model results/.../best_model.zip \\
        --episodes 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

RESULT_ROOT = Path(__file__).parent / 'result'

from stable_baselines3 import PPO, SAC

from gym_ocean.config import Config
from gym_ocean.envs import (
    TerrainFollowingEnv,
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
)
from gym_ocean.envs.wrappers.residual import (
    create_baseline_controller,
    wrap_residual_rl,
)

TASK_ENV_MAP = {
    'terrain_following': TerrainFollowingEnv,
    'path_following': PathFollowingEnv,
    'hover': HoverEnv,
    'trajectory_tracking': TrajectoryTrackingEnv,
    'docking': DockingEnv,
}

TASK_DEFAULT_CONTROLLER = {
    'terrain_following': 'los_pid',
    'path_following': 'pid',
    'hover': 'hover_pid',
    'trajectory_tracking': 'trajectory_tracking',
    'docking': 'docking_pid',
}


def run_pid_episodes(env, controller, n_episodes: int, seed: int) -> List[Dict]:
    """Evaluate a pure PID controller."""
    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        controller.reset()
        ep_return, ep_len, collisions = 0.0, 0, 0
        done = False
        while not done:
            action = controller.compute_action(env)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1
            if info.get('safety_metrics', {}).get('collided', False):
                collisions += 1
            done = terminated or truncated

        results.append({
            'return': ep_return,
            'length': ep_len,
            'collisions': collisions,
            'completed': info.get('episode', {}).get('success', False),
        })
    return results


def run_rl_episodes(
    env, model, n_episodes: int, seed: int, deterministic: bool = True,
) -> List[Dict]:
    """Evaluate an RL model (pure, residual, or adaptive)."""
    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_return, ep_len, collisions = 0.0, 0, 0
        residual_norms: list[float] = []
        gate_values: list[float] = []
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1
            if info.get('safety_metrics', {}).get('collided', False):
                collisions += 1
            if 'residual_norm' in info:
                residual_norms.append(info['residual_norm'])
            if 'gate_value' in info:
                gate_values.append(info['gate_value'])
            done = terminated or truncated

        results.append({
            'return': ep_return,
            'length': ep_len,
            'collisions': collisions,
            'completed': info.get('episode', {}).get('success', False),
            'mean_residual_norm': float(np.mean(residual_norms)) if residual_norms else None,
            'residual_active_ratio': float(np.mean([n > 0.05 for n in residual_norms]))
            if residual_norms else None,
            'mean_gate_value': float(np.mean(gate_values)) if gate_values else None,
            'max_gate_value': float(np.max(gate_values)) if gate_values else None,
        })
    return results


def print_summary(name: str, results: List[Dict]):
    returns = [r['return'] for r in results]
    lengths = [r['length'] for r in results]
    col_counts = [r['collisions'] for r in results]
    completions = [r['completed'] for r in results]

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  Return:       {np.mean(returns):8.1f} ± {np.std(returns):.1f}")
    print(f"  Length:        {np.mean(lengths):8.0f} ± {np.std(lengths):.0f}")
    print(f"  Completion:    {np.mean(completions)*100:8.1f}%")
    print(f"  Collisions:    {np.sum(col_counts):8d} total ({np.mean(col_counts):.2f}/ep)")

    if results[0].get('mean_residual_norm') is not None:
        res_norms = [r['mean_residual_norm'] for r in results]
        res_active = [r['residual_active_ratio'] for r in results]
        print(f"  Residual norm: {np.mean(res_norms):8.3f} ± {np.std(res_norms):.3f}")
        print(f"  Residual active: {np.mean(res_active)*100:6.1f}%")

    if results[0].get('mean_gate_value') is not None:
        gate_vals = [r['mean_gate_value'] for r in results]
        max_gates = [r['max_gate_value'] for r in results]
        print(f"  Mean gate:     {np.mean(gate_vals):8.3f} ± {np.std(gate_vals):.3f}")
        print(f"  Max gate:      {np.mean(max_gates):8.3f}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Residual RL')
    parser.add_argument('--task', default='path_following',
                        choices=list(TASK_ENV_MAP.keys()))
    parser.add_argument('--config', default='path_following/curriculum/beginner')
    parser.add_argument('--controller', default='auto',
                        help='Baseline controller name or "auto"')
    parser.add_argument('--mode', default='additive',
                        choices=['additive', 'adaptive'])
    parser.add_argument('--residual-model', default=None,
                        help='Path to trained residual RL model')
    parser.add_argument('--pure-rl-model', default=None,
                        help='Path to pure RL model for comparison')
    parser.add_argument('--demo-aug-model', default=None,
                        help='Path to demo-augmented RL model')
    parser.add_argument('--scale', type=float, default=0.3)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=None,
                        help='Save results to npz file')
    args = parser.parse_args()

    if args.controller == 'auto':
        args.controller = TASK_DEFAULT_CONTROLLER.get(args.task, 'pid')

    config = Config.from_yaml(args.config)
    env_cls = TASK_ENV_MAP[args.task]

    all_results = {}

    # 1. PID baseline
    print("Evaluating PID baseline...")
    env = env_cls(env_config=config)
    ctrl = create_baseline_controller(args.controller)
    pid_results = run_pid_episodes(env, ctrl, args.episodes, args.seed)
    print_summary("PID Baseline", pid_results)
    all_results['pid'] = pid_results
    env.close()

    # 2. Residual RL
    if args.residual_model:
        mode_label = "Adaptive" if args.mode == 'adaptive' else "Additive"
        print(f"\nEvaluating {mode_label} Residual RL...")
        env = env_cls(env_config=config)
        env = wrap_residual_rl(
            env,
            baseline_name=args.controller,
            residual_scale=args.scale,
            augment_obs=True,
            mode=args.mode,
        )
        model = PPO.load(args.residual_model)
        res_results = run_rl_episodes(env, model, args.episodes, args.seed)
        print_summary(f"{mode_label} Residual RL (scale={args.scale})", res_results)
        all_results['residual'] = res_results
        env.close()

    # 3. Pure RL (optional)
    if args.pure_rl_model:
        print("\nEvaluating Pure RL...")
        env = env_cls(env_config=config)
        model = PPO.load(args.pure_rl_model)
        pure_results = run_rl_episodes(env, model, args.episodes, args.seed)
        print_summary("Pure RL (PPO)", pure_results)
        all_results['pure_rl'] = pure_results
        env.close()

    # 4. Demo-Augmented RL (optional)
    if args.demo_aug_model:
        print("\nEvaluating Demo-Augmented RL...")
        env = env_cls(env_config=config)
        model = SAC.load(args.demo_aug_model)
        da_results = run_rl_episodes(env, model, args.episodes, args.seed)
        print_summary("Demo-Aug RL (SAC)", da_results)
        all_results['demo_aug'] = da_results
        env.close()

    # Comparative summary
    print(f"\n{'='*60}")
    print("  Comparative Summary")
    print(f"{'='*60}")
    header = f"{'Method':<25} {'Return':>10} {'Completion':>12} {'Collisions':>12}"
    print(header)
    print('─' * len(header))
    for name, results in all_results.items():
        ret = np.mean([r['return'] for r in results])
        comp = np.mean([r['completed'] for r in results]) * 100
        col = np.sum([r['collisions'] for r in results])
        print(f"{name:<25} {ret:>10.1f} {comp:>11.1f}% {col:>12d}")

    output_path = args.output
    if output_path is None:
        result_name = args.residual_model or args.pure_rl_model or args.demo_aug_model or args.config
        result_stem = Path(result_name).stem if result_name else 'evaluation'
        output_path = str(RESULT_ROOT / f'{result_stem}.npz')

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out), **{k: v for k, v in all_results.items()})
        print(f"\nResults saved to {out}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Comprehensive evaluation with proper task-completion metrics.

Fixes from previous evaluation scripts:
  - Correctly reads info['episode']['success'] (not 'is_success')
  - Collects per-step task metrics (cross_track_error, position_error, etc.)
  - Records termination reasons from TerminationTracker
  - Reports success rate, termination breakdown, and task-specific KPIs

Tasks evaluated (Docking excluded for now — too hard with current design):
  - PathFollowing:       success = reached_goal, KPI = cross_track_error, heading_error
  - Hover:               success = hold_duration met, KPI = position_error (RMSE)
  - TrajectoryTracking:  success = trajectory_complete, KPI = position_error (RMSE)

Usage:
    # Evaluate all 3 tasks × 3 methods (PID, Pure PPO, Res-PPO)
    python residual_rl/evaluate_comprehensive.py

    # Single task
    python residual_rl/evaluate_comprehensive.py --task path_following

    # Custom episodes / seeds
    python residual_rl/evaluate_comprehensive.py --episodes 100 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO

from gym_ocean.config import Config
from gym_ocean.envs import (
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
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
}

MODEL_BASE = Path("results/residual_rl/multi_task_20260302_001622")


def collect_episode_metrics(info: Dict[str, Any], task: str) -> Dict[str, Any]:
    """Extract task-specific metrics from the final step info."""
    metrics: Dict[str, Any] = {}

    episode_info = info.get('episode', {})
    metrics['success'] = episode_info.get('success', False)
    metrics['env_reward'] = episode_info.get('reward', None)

    termination = info.get('termination', {})
    metrics['termination_reason'] = termination.get('reason', 'unknown')
    metrics['termination_category'] = termination.get('reason_category', 'unknown')

    if task == 'path_following':
        metrics['progress'] = info.get('progress', 0.0)
        path_length = info.get('path_length', 1.0)
        if path_length > 0:
            metrics['progress_pct'] = metrics['progress'] / path_length * 100
        else:
            metrics['progress_pct'] = 0.0
        metrics['goal_distance'] = info.get('goal_distance', None)

    return metrics


def run_pid_evaluation(
    task_name: str, n_episodes: int, seed: int
) -> List[Dict[str, Any]]:
    """Evaluate PID controller with full metrics."""
    task = TASKS[task_name]
    results = []

    for ep in range(n_episodes):
        config = Config.from_yaml(task['config'])
        env = task['env_cls'](env_config=config)
        ctrl = create_baseline_controller(task['controller'])

        obs, _ = env.reset(seed=seed + ep)
        ctrl.reset()

        ep_return = 0.0
        ep_len = 0
        step_metrics: Dict[str, list] = defaultdict(list)
        done = False

        while not done:
            action = ctrl.compute_action(env)
            action = np.asarray(action, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1

            _collect_step_metrics(step_metrics, info, task_name)
            done = terminated or truncated

        ep_result = {
            'episode': ep,
            'return': float(ep_return),
            'length': ep_len,
            'terminated': bool(terminated),
            'truncated': bool(truncated),
        }
        ep_result.update(collect_episode_metrics(info, task_name))
        ep_result.update(_summarize_step_metrics(step_metrics, task_name))
        results.append(ep_result)
        env.close()

    return results


def run_rl_evaluation(
    task_name: str,
    model_path: str,
    n_episodes: int,
    seed: int,
    residual: bool = False,
    scale: float = 0.3,
) -> List[Dict[str, Any]]:
    """Evaluate an RL model with full metrics."""
    task = TASKS[task_name]
    model = PPO.load(model_path)
    results = []

    for ep in range(n_episodes):
        config = Config.from_yaml(task['config'])
        env = task['env_cls'](env_config=config)

        if residual:
            env = wrap_residual_rl(
                env,
                baseline_name=task['controller'],
                residual_scale=scale,
                augment_obs=True,
                mode='additive',
            )

        obs, _ = env.reset(seed=seed + ep)

        ep_return = 0.0
        ep_len = 0
        step_metrics: Dict[str, list] = defaultdict(list)
        residual_norms: list = []
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1

            _collect_step_metrics(step_metrics, info, task_name)
            if 'residual_norm' in info:
                residual_norms.append(info['residual_norm'])
            done = terminated or truncated

        ep_result = {
            'episode': ep,
            'return': float(ep_return),
            'length': ep_len,
            'terminated': bool(terminated),
            'truncated': bool(truncated),
        }
        ep_result.update(collect_episode_metrics(info, task_name))
        ep_result.update(_summarize_step_metrics(step_metrics, task_name))
        if residual_norms:
            ep_result['mean_residual_norm'] = float(np.mean(residual_norms))
        results.append(ep_result)
        env.close()

    return results


def _collect_step_metrics(
    step_metrics: Dict[str, list], info: Dict[str, Any], task: str
):
    """Accumulate per-step task metrics from info dict."""
    rewards = info.get('rewards', {})

    if task == 'path_following':
        if 'raw_tracking' in rewards:
            step_metrics['reward_tracking'].append(rewards['raw_tracking'])
        cte = info.get('cross_track_error', rewards.get('cross_track_error'))
        if cte is not None:
            step_metrics['cross_track_error'].append(float(cte))
        he = info.get('heading_error', rewards.get('heading_error'))
        if he is not None:
            step_metrics['heading_error'].append(float(abs(he)))

    elif task == 'hover':
        pe = info.get('position_error')
        if pe is None:
            pe = rewards.get('position_error')
        if pe is not None:
            if isinstance(pe, np.ndarray):
                pe = float(np.linalg.norm(pe))
            step_metrics['position_error'].append(float(pe))
        stable = info.get('consecutive_stable_steps')
        if stable is not None:
            step_metrics['consecutive_stable_steps'].append(int(stable))

    elif task == 'trajectory_tracking':
        pe = info.get('position_error')
        if pe is None:
            pe = rewards.get('position_error')
        if pe is not None:
            if isinstance(pe, np.ndarray):
                pe = float(np.linalg.norm(pe))
            step_metrics['position_error'].append(float(pe))


def _summarize_step_metrics(
    step_metrics: Dict[str, list], task: str
) -> Dict[str, Any]:
    """Compute summary statistics from accumulated step metrics."""
    summary: Dict[str, Any] = {}

    if task == 'path_following':
        if step_metrics['cross_track_error']:
            cte = np.array(step_metrics['cross_track_error'])
            summary['cte_mean'] = float(np.mean(cte))
            summary['cte_max'] = float(np.max(cte))
            summary['cte_rmse'] = float(np.sqrt(np.mean(cte ** 2)))
        if step_metrics['heading_error']:
            he = np.array(step_metrics['heading_error'])
            summary['heading_error_mean'] = float(np.mean(he))
            summary['heading_error_max'] = float(np.max(he))

    elif task == 'hover':
        if step_metrics['position_error']:
            pe = np.array(step_metrics['position_error'])
            summary['pos_error_mean'] = float(np.mean(pe))
            summary['pos_error_max'] = float(np.max(pe))
            summary['pos_error_rmse'] = float(np.sqrt(np.mean(pe ** 2)))
            summary['pos_error_final'] = float(pe[-1])
        if step_metrics['consecutive_stable_steps']:
            summary['max_stable_steps'] = int(max(step_metrics['consecutive_stable_steps']))

    elif task == 'trajectory_tracking':
        if step_metrics['position_error']:
            pe = np.array(step_metrics['position_error'])
            summary['pos_error_mean'] = float(np.mean(pe))
            summary['pos_error_max'] = float(np.max(pe))
            summary['pos_error_rmse'] = float(np.sqrt(np.mean(pe ** 2)))

    return summary


def print_task_report(task: str, method_results: Dict[str, List[Dict]]):
    """Print a formatted report for one task."""
    print(f"\n{'='*80}")
    print(f"  TASK: {task.upper()}")
    print(f"{'='*80}")

    header_parts = [
        f"{'Method':<15}",
        f"{'Return':>10}",
        f"{'Success%':>10}",
        f"{'Length':>8}",
    ]
    if task == 'path_following':
        header_parts += [f"{'CTE_RMSE':>10}", f"{'HE_mean':>10}", f"{'Progress%':>10}"]
    elif task == 'hover':
        header_parts += [f"{'PE_RMSE':>10}", f"{'PE_final':>10}", f"{'MaxStable':>10}"]
    elif task == 'trajectory_tracking':
        header_parts += [f"{'PE_RMSE':>10}", f"{'PE_mean':>10}"]
    print("".join(header_parts))
    print("-" * len("".join(header_parts)))

    for method, results in method_results.items():
        returns = [r['return'] for r in results]
        successes = [r.get('success', False) for r in results]
        lengths = [r['length'] for r in results]

        parts = [
            f"{method:<15}",
            f"{np.mean(returns):>8.1f}±{np.std(returns):<4.0f}",
            f"{np.mean(successes)*100:>8.1f}%",
            f"{np.mean(lengths):>8.0f}",
        ]

        if task == 'path_following':
            cte_vals = [r.get('cte_rmse', float('nan')) for r in results]
            he_vals = [r.get('heading_error_mean', float('nan')) for r in results]
            prog_vals = [r.get('progress_pct', 0) for r in results]
            parts += [
                f"{np.nanmean(cte_vals):>10.2f}",
                f"{np.nanmean(he_vals):>10.3f}",
                f"{np.mean(prog_vals):>9.1f}%",
            ]
        elif task == 'hover':
            pe_rmse = [r.get('pos_error_rmse', float('nan')) for r in results]
            pe_final = [r.get('pos_error_final', float('nan')) for r in results]
            max_stable = [r.get('max_stable_steps', 0) for r in results]
            parts += [
                f"{np.nanmean(pe_rmse):>10.2f}",
                f"{np.nanmean(pe_final):>10.2f}",
                f"{np.mean(max_stable):>10.0f}",
            ]
        elif task == 'trajectory_tracking':
            pe_rmse = [r.get('pos_error_rmse', float('nan')) for r in results]
            pe_mean = [r.get('pos_error_mean', float('nan')) for r in results]
            parts += [
                f"{np.nanmean(pe_rmse):>10.2f}",
                f"{np.nanmean(pe_mean):>10.2f}",
            ]

        print("".join(parts))

    # Termination breakdown
    print(f"\n  Termination Breakdown:")
    for method, results in method_results.items():
        reasons = defaultdict(int)
        for r in results:
            cat = r.get('termination_category', 'unknown')
            reason = r.get('termination_reason', 'unknown')
            reasons[f"{cat}/{reason}"] += 1
        sorted_reasons = sorted(reasons.items(), key=lambda x: -x[1])
        top = ", ".join(f"{k}={v}" for k, v in sorted_reasons[:5])
        print(f"    {method:<15} {top}")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Residual RL Evaluation')
    parser.add_argument('--task', nargs='+', default=None,
                        choices=list(TASKS.keys()))
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=5000)
    parser.add_argument('--model-base', default=str(MODEL_BASE))
    parser.add_argument('--output', default=None,
                        help='Output JSON path (auto-generated if not set)')
    args = parser.parse_args()

    tasks = args.task or list(TASKS.keys())
    model_base = Path(args.model_base)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(f'results/residual_rl/comprehensive_eval_{timestamp}')
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'#'*80}")
    print(f"  COMPREHENSIVE RESIDUAL RL EVALUATION")
    print(f"  Tasks:    {tasks}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Seed:     {args.seed}")
    print(f"  Models:   {model_base}")
    print(f"  Output:   {output_dir}")
    print(f"{'#'*80}")

    all_results = {}
    t0 = time.time()

    for task_name in tasks:
        print(f"\n{'>'*40}")
        print(f"  Evaluating: {task_name}")
        print(f"{'>'*40}")

        method_results = {}

        # --- PID ---
        print(f"  [1/3] PID baseline...")
        t1 = time.time()
        method_results['PID'] = run_pid_evaluation(task_name, args.episodes, args.seed)
        print(f"         done in {time.time()-t1:.0f}s")

        # --- Pure PPO ---
        pure_model = model_base / task_name / 'pure_ppo' / 'best' / 'best_model'
        if pure_model.with_suffix('.zip').exists():
            print(f"  [2/3] Pure PPO...")
            t1 = time.time()
            method_results['Pure_PPO'] = run_rl_evaluation(
                task_name, str(pure_model), args.episodes, args.seed,
                residual=False,
            )
            print(f"         done in {time.time()-t1:.0f}s")
        else:
            print(f"  [2/3] Pure PPO — model not found, skipping")

        # --- Res-PPO ---
        res_model = model_base / task_name / 'res_ppo' / 'best' / 'best_model'
        if res_model.with_suffix('.zip').exists():
            print(f"  [3/3] Res-PPO...")
            t1 = time.time()
            method_results['Res_PPO'] = run_rl_evaluation(
                task_name, str(res_model), args.episodes, args.seed,
                residual=True, scale=0.3,
            )
            print(f"         done in {time.time()-t1:.0f}s")
        else:
            print(f"  [3/3] Res-PPO — model not found, skipping")

        print_task_report(task_name, method_results)
        all_results[task_name] = method_results

    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"  Total evaluation time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*80}")

    # Save full results
    save_data = {}
    for task_name, method_results in all_results.items():
        for method, results in method_results.items():
            key = f"{task_name}__{method}"
            save_data[key] = results

    out_file = output_dir / 'results.json'
    with open(out_file, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Full results saved to: {out_file}")

    # Save compact summary
    summary = {}
    for task_name, method_results in all_results.items():
        summary[task_name] = {}
        for method, results in method_results.items():
            returns = [r['return'] for r in results]
            successes = [r.get('success', False) for r in results]
            lengths = [r['length'] for r in results]

            s = {
                'mean_return': float(np.mean(returns)),
                'std_return': float(np.std(returns)),
                'success_rate': float(np.mean(successes)),
                'mean_length': float(np.mean(lengths)),
                'n_episodes': len(results),
            }

            if task_name == 'path_following':
                s['cte_rmse'] = float(np.nanmean([r.get('cte_rmse', float('nan')) for r in results]))
                s['heading_error_mean'] = float(np.nanmean([r.get('heading_error_mean', float('nan')) for r in results]))
                s['progress_pct'] = float(np.mean([r.get('progress_pct', 0) for r in results]))
            elif task_name == 'hover':
                s['pos_error_rmse'] = float(np.nanmean([r.get('pos_error_rmse', float('nan')) for r in results]))
                s['pos_error_final'] = float(np.nanmean([r.get('pos_error_final', float('nan')) for r in results]))
            elif task_name == 'trajectory_tracking':
                s['pos_error_rmse'] = float(np.nanmean([r.get('pos_error_rmse', float('nan')) for r in results]))
                s['pos_error_mean'] = float(np.nanmean([r.get('pos_error_mean', float('nan')) for r in results]))

            # Termination breakdown
            reasons = defaultdict(int)
            for r in results:
                reasons[r.get('termination_reason', 'unknown')] += 1
            s['termination_breakdown'] = dict(reasons)

            summary[task_name][method] = s

    summary_file = output_dir / 'summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to: {summary_file}")


if __name__ == '__main__':
    main()

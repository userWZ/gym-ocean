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
    python algorithms/residual_rl/analyze_gating.py
    python algorithms/residual_rl/analyze_gating.py \
        --task path_following --difficulty moderate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from gym_ocean.config import Config
from gym_ocean.envs.wrappers.residual import wrap_residual_rl
from algorithms.residual_rl.registry import (
    OUTPUT_ROOT,
    RESULT_ROOT,
    TASKS,
    get_task,
    task_names,
)


def _json_safe(value: Any) -> Any:
    """Convert numpy values from env info into JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _numeric_scalar(value: Any) -> Optional[float]:
    """Return a finite scalar from a metric value, using norm for vectors."""
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    scalar = float(arr.reshape(-1)[0]) if arr.size == 1 else float(np.linalg.norm(arr))
    if np.isfinite(scalar):
        return scalar
    return None


def collect_gate_trajectory(task: str, difficulty: str,
                            model_path: Path,
                            n_episodes: int = 20,
                            gate_scale: float = 10.0,
                            gate_init_beta: float = -2.0) -> List[Dict]:
    """Run AR-PPO and collect per-step gate values with state info."""
    from stable_baselines3 import PPO

    task_info = get_task(task)
    config_name = task_info.configs[difficulty]
    env_cls = task_info.env_cls
    baseline = task_info.baseline

    model = PPO.load(str(model_path))

    all_trajectories = []

    for ep in range(n_episodes):
        cfg = Config.from_yaml(config_name)
        env = env_cls(env_config=cfg)
        env = wrap_residual_rl(
            env,
            baseline_name=baseline,
            mode='adaptive',
            augment_obs=True,
            gate_scale=gate_scale,
            gate_init_beta=gate_init_beta,
        )

        obs, info = env.reset(seed=ep * 37)

        trajectory = {
            'episode': ep,
            'gate_values': [],
            'gate_raws': [],
            'timesteps': [],
            'positions': [],
            'velocities': [],
            'current_magnitudes': [],
            'residual_norms': [],
            'rewards': [],
            'task_metrics': [],
        }

        step = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            trajectory['gate_values'].append(
                float(info.get('gate_value', 0.0)))
            trajectory['gate_raws'].append(
                float(info.get('gate_raw', 0.0)))
            trajectory['timesteps'].append(step)
            trajectory['residual_norms'].append(
                float(info.get('residual_norm', 0.0)))
            trajectory['rewards'].append(float(reward))
            trajectory['task_metrics'].append(
                _json_safe(info.get('task_metrics', {}))
            )

            vehicle = env.unwrapped.vehicle
            trajectory['positions'].append(vehicle.position.tolist())
            trajectory['velocities'].append(
                float(np.linalg.norm(vehicle.relative_velocity[:3])))
            current_mag = 0.0
            current = getattr(env.unwrapped, 'current', None)
            if current is not None:
                try:
                    if hasattr(current, 'get_velocity'):
                        current_vel = current.get_velocity(vehicle.position)
                    else:
                        current_vel = current(vehicle.state)
                    current_mag = float(
                        np.linalg.norm(np.asarray(current_vel)[:3])
                    )
                except Exception:
                    current_mag = 0.0
            trajectory['current_magnitudes'].append(current_mag)

            step += 1

        trajectory['total_reward'] = sum(trajectory['rewards'])
        trajectory['success'] = bool(terminated)
        trajectory['length'] = step
        all_trajectories.append(trajectory)
        env.close()

    return all_trajectories


def _task_metric_keys(task: str) -> Sequence[Tuple[str, str]]:
    """Task-specific metrics to correlate against the learned gate."""
    common = [('progress', 'Progress'), ('time_progress', 'Time Progress')]
    if task == 'path_following':
        return [('cross_track_error', 'Cross-Track Error'),
                ('heading_error', 'Heading Error')] + common
    if task == 'hover':
        return [('position_error', 'Position Error')] + common
    if task == 'trajectory_tracking':
        return [('position_error_norm', 'Position Error'),
                ('cross_track_error', 'Cross-Track Error')] + common
    if task == 'terrain_following':
        return [('clearance_error', 'Clearance Error'),
                ('cross_track_error', 'Cross-Track Error')] + common
    return common


def _flatten_gate_metric(
    trajectories: List[Dict],
    *,
    metric_key: Optional[str] = None,
    series_key: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    gates: List[float] = []
    values: List[float] = []
    for traj in trajectories:
        gate_vals = traj.get('gate_values', [])
        if series_key:
            series = traj.get(series_key, [])
            for gate, value in zip(gate_vals, series):
                scalar = _numeric_scalar(value)
                if scalar is not None:
                    gates.append(float(gate))
                    values.append(scalar)
        elif metric_key:
            metrics = traj.get('task_metrics', [])
            for gate, metric in zip(gate_vals, metrics):
                value = metric.get(metric_key) if isinstance(metric, dict) else None
                scalar = _numeric_scalar(value)
                if scalar is not None:
                    gates.append(float(gate))
                    values.append(scalar)
    return np.asarray(gates, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 3 or len(y) < 3:
        return None
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return None
    return float(np.corrcoef(x, y)[0, 1])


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


def plot_gate_correlations(
    trajectories: List[Dict],
    task: str,
    difficulty: str,
    output_dir: Path,
) -> Dict[str, Optional[float]]:
    """Plot gate vs task error/current/progress correlations."""
    correlation_summary: Dict[str, Optional[float]] = {}
    series_specs: List[Tuple[str, str, Optional[str], Optional[str]]] = [
        (label, key, None, None) for key, label in _task_metric_keys(task)
    ]
    series_specs.extend([
        ('Current Magnitude', 'current_magnitude', None, 'current_magnitudes'),
        ('Residual Norm', 'residual_norm', None, 'residual_norms'),
    ])

    valid_series = []
    for label, name, metric_key, series_key in series_specs:
        gates, values = _flatten_gate_metric(
            trajectories,
            metric_key=name if series_key is None else metric_key,
            series_key=series_key,
        )
        corr = _pearson(gates, values)
        correlation_summary[name] = corr
        if len(gates) > 0:
            valid_series.append((label, name, gates, values, corr))

    if not HAS_MPL or not valid_series:
        return correlation_summary

    n_cols = min(3, len(valid_series))
    n_rows = int(np.ceil(len(valid_series) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, (label, _name, gates, values, corr) in zip(axes, valid_series):
        ax.scatter(gates, values, s=8, alpha=0.25)
        corr_text = 'n/a' if corr is None else f'{corr:.3f}'
        ax.set_title(f'{label} (r={corr_text})')
        ax.set_xlabel('Gate Value')
        ax.set_ylabel(label)
        ax.set_xlim(0, 1)

    for ax in axes[len(valid_series):]:
        ax.axis('off')

    plt.tight_layout()
    stem = f'gate_correlations_{task}_{difficulty}'
    plt.savefig(output_dir / f'{stem}.png', dpi=150)
    plt.savefig(output_dir / f'{stem}.pdf')
    plt.close()
    return correlation_summary


def plot_cross_task_gate_comparison(all_data: Dict, output_dir: Path):
    """Compare gate distributions across tasks (core paper figure)."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4))
    axes = np.atleast_1d(axes)
    task_labels = {name: spec.label for name, spec in TASKS.items()}
    diff_colors = {'calm': '#2196F3', 'moderate': '#FF9800', 'rough': '#F44336'}

    for task_idx, task in enumerate(TASKS.keys()):
        ax = axes[task_idx]

        for diff in TASKS[task].difficulties:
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
    parser.add_argument('--task', nargs='+', default=None, choices=task_names())
    parser.add_argument('--difficulty', nargs='+', default=None)
    parser.add_argument('--results-dir', default=str(RESULT_ROOT / 'paper'))
    parser.add_argument('--models-dir', default=str(OUTPUT_ROOT / 'paper'))
    parser.add_argument('--n-episodes', type=int, default=20)
    parser.add_argument('--gate-scale', type=float, default=10.0)
    parser.add_argument('--gate-init-beta', type=float, default=-2.0)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    models_dir = Path(args.models_dir)
    output_dir = results_dir / 'gate_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = args.task or task_names()
    difficulties = args.difficulty or ['calm', 'moderate', 'rough']

    all_data = {}
    correlation_data = {}

    for task in tasks:
        for diff in difficulties:
            if diff not in TASKS[task].configs:
                continue
            model_path = (models_dir / task / diff / 'ar_ppo' /
                          'seed_42' / 'best_model' / 'best_model.zip')
            if not model_path.exists():
                model_path = (models_dir / task / diff / 'ar_ppo' /
                              'seed_42' / 'final_model.zip')
            if not model_path.exists():
                print(f"No AR-PPO model found for {task}/{diff}")
                continue

            print(f"Analyzing {task}/{diff}...")
            trajectories = collect_gate_trajectory(
                task,
                diff,
                model_path,
                args.n_episodes,
                gate_scale=args.gate_scale,
                gate_init_beta=args.gate_init_beta,
            )

            key = f'{task}_{diff}'
            all_data[key] = trajectories

            with open(output_dir / f'{key}_trajectories.json', 'w') as f:
                json.dump(trajectories, f)

            plot_gate_over_time(trajectories, task, diff, output_dir)
            correlation_data[key] = plot_gate_correlations(
                trajectories, task, diff, output_dir
            )

            gate_means = [traj['total_reward'] for traj in trajectories]
            gate_vals = []
            for t in trajectories:
                gate_vals.extend(t['gate_values'])
            print(f"  Mean gate: {np.mean(gate_vals):.4f}, "
                  f"Std: {np.std(gate_vals):.4f}, "
                  f"Mean reward: {np.mean(gate_means):.1f}")

    if all_data:
        plot_cross_task_gate_comparison(all_data, output_dir)
        with open(output_dir / 'gate_correlation_summary.json', 'w') as f:
            json.dump(correlation_data, f, indent=2)


if __name__ == '__main__':
    main()

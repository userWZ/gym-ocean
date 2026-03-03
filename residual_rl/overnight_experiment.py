#!/usr/bin/env python3
"""
Overnight Experiment Suite for Residual RL.

Runs all pending experiments in sequence:
  Phase 1: Train missing Docking models (Pure PPO + Res-PPO, 200K)
  Phase 2: Evaluate all 4 tasks × 3 methods (50 episodes each)
  Phase 3: Scale ablation on PathFollowing (α = 0.1, 0.2, 0.3, 0.5)
  Phase 4: Extended training on PathFollowing (500K steps)
  Phase 5: Generate summary report

All results saved to results/residual_rl/overnight_{timestamp}/
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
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

SEED = 42
MULTI_TASK_DIR = Path("results/residual_rl/multi_task_20260302_001622")


def make_env(task_name, seed, rank, log_dir=None, residual=False, scale=0.3):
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


def train_ppo(task_name, output_dir, seed, timesteps, residual=False, scale=0.3):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_dir = str(out / 'logs')
    Path(log_dir).mkdir(exist_ok=True)

    train_env = DummyVecEnv([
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


def evaluate_method(task_name, model_path=None, residual=False, scale=0.3,
                    n_episodes=50, use_pid=False):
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
    residual_norms = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=5000 + ep)
        if ctrl:
            ctrl.reset()
        done, r_sum, length = False, 0.0, 0
        ep_norms = []
        while not done:
            if ctrl:
                a = ctrl.compute_action(env)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            r_sum += r
            length += 1
            if 'residual_norm' in info:
                ep_norms.append(info['residual_norm'])
            done = term or trunc
        rets.append(r_sum)
        lens.append(length)
        if ep_norms:
            residual_norms.append(np.mean(ep_norms))
    env.close()
    return {
        'returns': rets,
        'lengths': lens,
        'mean_return': float(np.mean(rets)),
        'std_return': float(np.std(rets)),
        'mean_length': float(np.mean(lens)),
        'mean_residual_norm': float(np.mean(residual_norms)) if residual_norms else None,
    }


def get_training_curve(eval_dir):
    f = Path(eval_dir) / 'evaluations.npz'
    if not f.exists():
        return []
    data = np.load(str(f))
    ts, rets = data['timesteps'], data['results']
    return [(int(ts[i]), float(rets[i].mean())) for i in range(len(ts))]


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(f'results/residual_rl/overnight_{ts}')
    out_dir.mkdir(parents=True, exist_ok=True)

    log_file = out_dir / 'experiment_log.txt'

    def log(msg):
        print(msg, flush=True)
        with open(log_file, 'a') as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")

    log("=" * 70)
    log(f"OVERNIGHT EXPERIMENT SUITE — {ts}")
    log(f"Output: {out_dir}")
    log("=" * 70)

    all_results = {}

    # ════════════════════════════════════════════════════════════════
    # PHASE 1: Train missing Docking models
    # ════════════════════════════════════════════════════════════════
    log("\n" + "▶" * 35)
    log("PHASE 1: Train missing models (Docking)")
    log("▶" * 35)

    for task_name in TASKS:
        for method, residual in [('pure_ppo', False), ('res_ppo', True)]:
            model_dir = MULTI_TASK_DIR / task_name / method
            best_file = model_dir / 'best' / 'best_model.zip'
            if best_file.exists():
                log(f"  {task_name}/{method}: already trained ✓")
                continue

            log(f"  Training {task_name}/{method} (200K steps)...")
            try:
                elapsed = train_ppo(
                    task_name, str(model_dir),
                    SEED, 200_000, residual=residual,
                )
                log(f"  {task_name}/{method}: done in {elapsed:.0f}s ✓")
            except Exception as e:
                log(f"  {task_name}/{method}: FAILED — {e}")

    # ════════════════════════════════════════════════════════════════
    # PHASE 2: Evaluate all 4 tasks × 3 methods
    # ════════════════════════════════════════════════════════════════
    log("\n" + "▶" * 35)
    log("PHASE 2: Full evaluation (4 tasks × 3 methods, 50 episodes)")
    log("▶" * 35)

    for task_name in TASKS:
        log(f"\n  ── {task_name} ──")
        task_results = {}

        # PID
        log(f"    Evaluating PID...")
        task_results['pid'] = evaluate_method(task_name, use_pid=True)

        # Pure PPO
        pure_model = MULTI_TASK_DIR / task_name / 'pure_ppo' / 'best' / 'best_model'
        if pure_model.with_suffix('.zip').exists():
            log(f"    Evaluating Pure PPO...")
            task_results['pure_ppo'] = evaluate_method(
                task_name, model_path=pure_model, residual=False,
            )
            task_results['pure_ppo']['training_curve'] = get_training_curve(
                MULTI_TASK_DIR / task_name / 'pure_ppo' / 'eval_logs'
            )
        else:
            log(f"    Pure PPO: no model found")

        # Res-PPO
        res_model = MULTI_TASK_DIR / task_name / 'res_ppo' / 'best' / 'best_model'
        if res_model.with_suffix('.zip').exists():
            log(f"    Evaluating Res-PPO...")
            task_results['res_ppo'] = evaluate_method(
                task_name, model_path=res_model, residual=True,
            )
            task_results['res_ppo']['training_curve'] = get_training_curve(
                MULTI_TASK_DIR / task_name / 'res_ppo' / 'eval_logs'
            )
        else:
            log(f"    Res-PPO: no model found")

        all_results[task_name] = task_results

        # Print per-task
        pid_m = task_results['pid']['mean_return']
        log(f"\n    {'Method':<15} {'Return':>18} {'Length':>10} {'vs PID':>10}")
        log(f"    {'-' * 53}")
        for method, data in task_results.items():
            m = data['mean_return']
            s = data['std_return']
            l = data['mean_length']
            improv = (m - pid_m) / abs(pid_m) * 100 if pid_m != 0 else 0
            extra = ""
            if data.get('mean_residual_norm') is not None:
                extra = f"  res_norm={data['mean_residual_norm']:.3f}"
            log(f"    {method:<15} {m:>8.1f} ± {s:<7.1f} {l:>8.0f} {improv:>+8.1f}%{extra}")

    # ════════════════════════════════════════════════════════════════
    # PHASE 3: Scale ablation on PathFollowing
    # ════════════════════════════════════════════════════════════════
    log("\n" + "▶" * 35)
    log("PHASE 3: Scale ablation (PathFollowing, 200K steps)")
    log("▶" * 35)

    ablation_dir = out_dir / 'scale_ablation'
    ablation_results = {}

    for alpha in [0.1, 0.2, 0.3, 0.5]:
        label = f"alpha_{alpha}"
        model_dir = ablation_dir / label
        best_file = model_dir / 'best' / 'best_model.zip'

        if not best_file.exists():
            log(f"  Training Res-PPO (α={alpha})...")
            try:
                elapsed = train_ppo(
                    'path_following', str(model_dir),
                    SEED, 200_000, residual=True, scale=alpha,
                )
                log(f"  α={alpha}: trained in {elapsed:.0f}s")
            except Exception as e:
                log(f"  α={alpha}: FAILED — {e}")
                continue

        if best_file.exists():
            log(f"  Evaluating α={alpha}...")
            res = evaluate_method(
                'path_following',
                model_path=model_dir / 'best' / 'best_model',
                residual=True, scale=alpha,
            )
            res['training_curve'] = get_training_curve(model_dir / 'eval_logs')
            ablation_results[label] = res
            log(f"  α={alpha}: return={res['mean_return']:.1f} ± {res['std_return']:.1f}")

    all_results['scale_ablation'] = ablation_results

    # ════════════════════════════════════════════════════════════════
    # PHASE 4: Extended training (PathFollowing, 500K steps)
    # ════════════════════════════════════════════════════════════════
    log("\n" + "▶" * 35)
    log("PHASE 4: Extended training (PathFollowing, 500K steps)")
    log("▶" * 35)

    extended_dir = out_dir / 'extended_500k'
    extended_results = {}

    for method, residual in [('pure_ppo', False), ('res_ppo', True)]:
        model_dir = extended_dir / method
        best_file = model_dir / 'best' / 'best_model.zip'

        if not best_file.exists():
            log(f"  Training {method} (500K)...")
            try:
                elapsed = train_ppo(
                    'path_following', str(model_dir),
                    SEED, 500_000, residual=residual,
                )
                log(f"  {method}: done in {elapsed:.0f}s")
            except Exception as e:
                log(f"  {method}: FAILED — {e}")
                continue

        if best_file.exists():
            log(f"  Evaluating {method} (500K)...")
            res = evaluate_method(
                'path_following',
                model_path=model_dir / 'best' / 'best_model',
                residual=residual,
            )
            res['training_curve'] = get_training_curve(model_dir / 'eval_logs')
            extended_results[method] = res
            log(f"  {method}: return={res['mean_return']:.1f} ± {res['std_return']:.1f}")

    all_results['extended_500k'] = extended_results

    # ════════════════════════════════════════════════════════════════
    # PHASE 5: Summary Report
    # ════════════════════════════════════════════════════════════════
    log("\n" + "=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)

    # Multi-task table
    log(f"\n{'Task':<22} {'PID':>12} {'Pure PPO':>12} {'Res-PPO':>12} {'Improv%':>10}")
    log("-" * 68)
    for task_name in ['path_following', 'hover', 'trajectory_tracking', 'docking']:
        if task_name not in all_results:
            continue
        res = all_results[task_name]
        pid_m = res.get('pid', {}).get('mean_return', 0)
        pure_m = res.get('pure_ppo', {}).get('mean_return', 0)
        res_m = res.get('res_ppo', {}).get('mean_return', 0)
        improv = (res_m - pid_m) / abs(pid_m) * 100 if pid_m != 0 else 0
        log(f"{task_name:<22} {pid_m:>10.1f} {pure_m:>12.1f} {res_m:>12.1f} {improv:>+8.1f}%")

    # Scale ablation table
    if ablation_results:
        log(f"\nScale Ablation (PathFollowing):")
        log(f"  {'Alpha':<10} {'Return':>15} {'Residual Norm':>15}")
        log(f"  {'-' * 40}")
        for label, res in sorted(ablation_results.items()):
            alpha = label.split('_')[1]
            rn = res.get('mean_residual_norm', 0) or 0
            log(f"  {alpha:<10} {res['mean_return']:>8.1f} ± {res['std_return']:<5.1f} {rn:>12.3f}")

    # Extended training table
    if extended_results:
        log(f"\nExtended Training (PathFollowing, 500K):")
        pid_m = all_results.get('path_following', {}).get('pid', {}).get('mean_return', 0)
        for method, res in extended_results.items():
            improv = (res['mean_return'] - pid_m) / abs(pid_m) * 100 if pid_m != 0 else 0
            log(f"  {method}: return={res['mean_return']:.1f} ± {res['std_return']:.1f}  vs PID: {improv:+.1f}%")

    # Save all results
    save_data = {}
    for key, val in all_results.items():
        if isinstance(val, dict):
            for method, data in val.items():
                if isinstance(data, dict) and 'returns' in data:
                    save_data[f'{key}_{method}_returns'] = data['returns']
                    save_data[f'{key}_{method}_lengths'] = data['lengths']
    np.savez(str(out_dir / 'all_results.npz'), **save_data)

    summary_json = {}
    for key, val in all_results.items():
        if isinstance(val, dict):
            summary_json[key] = {}
            for method, data in val.items():
                if isinstance(data, dict) and 'mean_return' in data:
                    summary_json[key][method] = {
                        'mean_return': data['mean_return'],
                        'std_return': data['std_return'],
                        'mean_length': data['mean_length'],
                        'mean_residual_norm': data.get('mean_residual_norm'),
                        'training_curve': data.get('training_curve', []),
                    }
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary_json, f, indent=2)

    log(f"\nAll results saved to {out_dir}")
    log(f"Experiment completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)


if __name__ == '__main__':
    main()

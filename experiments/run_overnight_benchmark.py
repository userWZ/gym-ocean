#!/usr/bin/env python3
"""
Overnight benchmark: PPO / SAC / Residual-RL × PF / TT / TF × calm / moderate.

18 experiments distributed across 3 GPUs (6 per GPU, sequential within each).
GPU 3 is excluded (occupied). Launch with experiments/launch_overnight.sh
or run a single GPU queue:

    CUDA_VISIBLE_DEVICES=0 python experiments/run_overnight_benchmark.py --gpu-id 0

Flags:
    --gpu-id        Which GPU queue to run (0-2)
    --timesteps     Per-experiment training budget (default 2_000_000)
    --seed          Global random seed (default 42)
    --output-dir    Base output directory
    --quick         Quick smoke-test mode (1000 timesteps, 2 envs)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config, EnvironsConfig
from gym_ocean.envs import (
    PathFollowingEnv,
    TrajectoryTrackingEnv,
    TerrainFollowingEnv,
)
from gym_ocean.envs.wrappers.residual import wrap_residual_rl

# ═══════════════════════════════════════════════════════════════════════════════
# Task / algorithm registry
# ═══════════════════════════════════════════════════════════════════════════════

TASK_ENV_CLS = {
    'path_following': PathFollowingEnv,
    'trajectory_tracking': TrajectoryTrackingEnv,
    'terrain_following': TerrainFollowingEnv,
}

TASK_SHORT = {
    'path_following': 'pf',
    'trajectory_tracking': 'tt',
    'terrain_following': 'tf',
}

TASK_RESIDUAL_BASELINE = {
    'path_following': 'pid',
    'trajectory_tracking': 'trajectory_tracking',
    'terrain_following': 'los_pid',
}

ALGO_CLS = {'ppo': PPO, 'sac': SAC}

# Config presets — maps (task, difficulty) to a YAML preset path.
# For residual-RL the presets live under residual_rl/; for plain RL we reuse
# the same preset (the residual wrapper is simply not applied).
CONFIG_PRESETS = {
    ('path_following', 'calm'):       'residual_rl/pf_calm',
    ('path_following', 'moderate'):   'residual_rl/pf_moderate',
    ('trajectory_tracking', 'calm'):  'residual_rl/tt_calm',
    ('trajectory_tracking', 'moderate'): 'residual_rl/tt_moderate',
    ('terrain_following', 'calm'):    'residual_rl/tf_calm',
    ('terrain_following', 'moderate'): 'residual_rl/tf_moderate',
}

# ═══════════════════════════════════════════════════════════════════════════════
# Experiment definitions — 18 experiments, balanced across 3 GPUs (0-2)
# GPU 3 is occupied (~20GB used), so all experiments run on GPUs 0-2.
# Each GPU: 6 experiments. Mix fast (PPO) + slow (SAC) + medium (Residual)
# to balance total wall time (~8-10h per GPU).
# ═══════════════════════════════════════════════════════════════════════════════

EXPERIMENTS: List[Dict[str, Any]] = [
    # GPU 0 — 6 experiments: all PPO (fast) + 2 SAC-calm (slow) → fills time
    {'algo': 'ppo',      'task': 'path_following',       'diff': 'calm',     'gpu': 0},
    {'algo': 'ppo',      'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 0},
    {'algo': 'ppo',      'task': 'terrain_following',    'diff': 'calm',     'gpu': 0},
    {'algo': 'ppo',      'task': 'path_following',       'diff': 'moderate', 'gpu': 0},
    {'algo': 'ppo',      'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 0},
    {'algo': 'ppo',      'task': 'terrain_following',    'diff': 'moderate', 'gpu': 0},
    # GPU 1 — 6 experiments: all SAC (slowest)
    {'algo': 'sac',      'task': 'path_following',       'diff': 'calm',     'gpu': 1},
    {'algo': 'sac',      'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 1},
    {'algo': 'sac',      'task': 'terrain_following',    'diff': 'calm',     'gpu': 1},
    {'algo': 'sac',      'task': 'path_following',       'diff': 'moderate', 'gpu': 1},
    {'algo': 'sac',      'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 1},
    {'algo': 'sac',      'task': 'terrain_following',    'diff': 'moderate', 'gpu': 1},
    # GPU 2 — 6 experiments: all Residual-RL (medium)
    {'algo': 'residual', 'task': 'path_following',       'diff': 'calm',     'gpu': 2},
    {'algo': 'residual', 'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 2},
    {'algo': 'residual', 'task': 'terrain_following',    'diff': 'calm',     'gpu': 2},
    {'algo': 'residual', 'task': 'path_following',       'diff': 'moderate', 'gpu': 2},
    {'algo': 'residual', 'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 2},
    {'algo': 'residual', 'task': 'terrain_following',    'diff': 'moderate', 'gpu': 2},
]

# ═══════════════════════════════════════════════════════════════════════════════
# Environment factory
# ═══════════════════════════════════════════════════════════════════════════════

def make_env(
    task: str,
    config_preset: str,
    seed: int,
    rank: int = 0,
    log_dir: Optional[str] = None,
    residual: bool = False,
    residual_baseline: str = 'pid',
    residual_scale: float = 0.3,
):
    def _init():
        config = Config.from_yaml(config_preset)
        env = TASK_ENV_CLS[task](env_config=config)

        if residual:
            env = wrap_residual_rl(
                env,
                baseline_name=residual_baseline,
                residual_scale=residual_scale,
                augment_obs=True,
                residual_penalty=0.0,
                mode='additive',
            )

        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)

        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


# ═══════════════════════════════════════════════════════════════════════════════
# Single experiment runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_experiment(
    exp: Dict[str, Any],
    total_timesteps: int,
    seed: int,
    base_output_dir: Path,
    n_envs_ppo: int = 32,
    n_envs_sac: int = 16,
) -> Dict[str, Any]:
    """Run one experiment and return a summary dict."""
    algo_name = exp['algo']
    task = exp['task']
    diff = exp['diff']
    task_short = TASK_SHORT[task]

    run_name = f"{algo_name}_{task_short}_{diff}"
    output_dir = base_output_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    config_preset = CONFIG_PRESETS[(task, diff)]
    is_residual = (algo_name == 'residual')
    sb3_algo = 'ppo' if is_residual else algo_name
    n_envs = n_envs_ppo if sb3_algo == 'ppo' else n_envs_sac

    print(f"\n{'='*70}")
    print(f"  [{run_name}] Starting")
    print(f"  Algorithm:  {algo_name} (SB3: {sb3_algo})")
    print(f"  Task:       {task}")
    print(f"  Difficulty: {diff}")
    print(f"  Config:     {config_preset}")
    print(f"  Timesteps:  {total_timesteps:,}")
    print(f"  N envs:     {n_envs}")
    if is_residual:
        print(f"  Baseline:   {TASK_RESIDUAL_BASELINE[task]}")
    print(f"  Output:     {output_dir}")
    print(f"{'='*70}")

    env_kwargs = dict(
        task=task,
        config_preset=config_preset,
        residual=is_residual,
        residual_baseline=TASK_RESIDUAL_BASELINE.get(task, 'pid'),
        residual_scale=0.3,
    )

    t0 = time.time()

    if n_envs > 1:
        train_env = SubprocVecEnv([
            make_env(**env_kwargs, seed=seed, rank=i, log_dir=str(log_dir))
            for i in range(n_envs)
        ])
    else:
        train_env = DummyVecEnv([
            make_env(**env_kwargs, seed=seed, rank=0, log_dir=str(log_dir))
        ])

    eval_env = DummyVecEnv([
        make_env(**env_kwargs, seed=seed + 10000, rank=0)
    ])

    eval_freq = max(total_timesteps // (20 * n_envs), 500)
    save_freq = max(total_timesteps // (10 * n_envs), 1000)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / 'best_model'),
        log_path=str(output_dir / 'eval_logs'),
        eval_freq=eval_freq,
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=str(output_dir / 'checkpoints'),
        name_prefix=run_name,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    policy_kwargs_ppo = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
    policy_kwargs_sac = dict(net_arch=dict(pi=[256, 256], qf=[256, 256]))

    algo_cls = ALGO_CLS[sb3_algo]
    if sb3_algo == 'ppo':
        model = algo_cls(
            'MlpPolicy', train_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs_ppo,
            verbose=0,
            tensorboard_log=str(output_dir / 'tb_logs'),
            seed=seed,
        )
    else:
        model = algo_cls(
            'MlpPolicy', train_env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=max(1000, n_envs * 100),
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            ent_coef='auto',
            policy_kwargs=policy_kwargs_sac,
            verbose=0,
            tensorboard_log=str(output_dir / 'tb_logs'),
            seed=seed,
        )

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    final_path = output_dir / 'final_model'
    model.save(str(final_path))

    elapsed = time.time() - t0

    train_env.close()
    eval_env.close()

    summary = {
        'run_name': run_name,
        'algo': algo_name,
        'task': task,
        'difficulty': diff,
        'timesteps': total_timesteps,
        'n_envs': n_envs,
        'elapsed_s': round(elapsed, 1),
        'throughput': round(total_timesteps / elapsed, 1) if elapsed > 0 else 0,
        'output_dir': str(output_dir),
    }

    print(f"\n  [{run_name}] Done in {elapsed/60:.1f} min "
          f"({summary['throughput']:.0f} steps/s)")

    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Overnight benchmark runner')
    parser.add_argument('--gpu-id', type=int, required=True,
                        help='GPU queue index (0-3)')
    parser.add_argument('--timesteps', type=int, default=2_000_000,
                        help='Training timesteps per experiment')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default=None,
                        help='Base output directory (auto-generated if omitted)')
    parser.add_argument('--n-envs-ppo', type=int, default=32,
                        help='Parallel envs for PPO/Residual')
    parser.add_argument('--n-envs-sac', type=int, default=16,
                        help='Parallel envs for SAC')
    parser.add_argument('--quick', action='store_true',
                        help='Smoke-test mode: 1000 steps, 2 envs')
    args = parser.parse_args()

    if args.quick:
        args.timesteps = 1000
        args.n_envs_ppo = 2
        args.n_envs_sac = 2

    if args.output_dir is None:
        date_str = datetime.now().strftime('%Y%m%d')
        args.output_dir = f'results/overnight_benchmark_{date_str}'
    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    queue = [e for e in EXPERIMENTS if e['gpu'] == args.gpu_id]
    if not queue:
        print(f"No experiments assigned to GPU {args.gpu_id}")
        return

    print(f"\n{'#'*70}")
    print(f"  Overnight Benchmark — GPU {args.gpu_id}")
    print(f"  {len(queue)} experiments, {args.timesteps:,} steps each")
    print(f"  Output: {base_output_dir}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#'*70}")

    results = []
    for i, exp in enumerate(queue):
        print(f"\n>>> Experiment {i+1}/{len(queue)} on GPU {args.gpu_id}")
        try:
            summary = run_experiment(
                exp,
                total_timesteps=args.timesteps,
                seed=args.seed,
                base_output_dir=base_output_dir,
                n_envs_ppo=args.n_envs_ppo,
                n_envs_sac=args.n_envs_sac,
            )
            summary['status'] = 'success'
        except Exception as e:
            print(f"\n  !!! FAILED: {e}")
            traceback.print_exc()
            summary = {
                'run_name': f"{exp['algo']}_{TASK_SHORT[exp['task']]}_{exp['diff']}",
                'status': 'failed',
                'error': str(e),
            }
        results.append(summary)

    summary_path = base_output_dir / f'gpu{args.gpu_id}_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'#'*70}")
    print(f"  GPU {args.gpu_id} — All {len(queue)} experiments complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Summary: {summary_path}")
    print(f"{'#'*70}")

    total_time = sum(r.get('elapsed_s', 0) for r in results)
    print(f"\n  Total wall time: {total_time/3600:.1f} hours")
    for r in results:
        status = r.get('status', '?')
        name = r.get('run_name', '?')
        elapsed = r.get('elapsed_s', 0)
        tp = r.get('throughput', 0)
        print(f"    {status:8s} | {name:30s} | {elapsed/60:6.1f} min | {tp:.0f} sps")


if __name__ == '__main__':
    main()

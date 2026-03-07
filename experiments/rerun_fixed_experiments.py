#!/usr/bin/env python3
"""
Rerun experiments that were affected by bugs found in the overnight benchmark.

Fixes applied:
  1. TrajectoryTracking YAML configs (tt_calm, tt_moderate): reward component
     names and task_config corrected to match TrajectoryTrackingReward.
  2. Residual-RL TerrainFollowing: replaced unstable LOS-PID baseline with
     robust waypoint-navigation PID controller.
  3. EvalCallback eval_freq now properly divided by n_envs.

Experiments to rerun (8 total, distributed across 3 GPUs):
  GPU 0: ppo_tt_calm, ppo_tt_moderate, residual_tf_calm
  GPU 1: sac_tt_calm, sac_tt_moderate, residual_tf_moderate
  GPU 2: residual_tt_calm, residual_tt_moderate

Usage:
    # Run all experiments for a specific GPU
    CUDA_VISIBLE_DEVICES=0 python experiments/rerun_fixed_experiments.py --gpu-id 0

    # Launch all GPUs in parallel
    bash experiments/launch_rerun.sh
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

from experiments.run_overnight_benchmark import (
    run_experiment,
    TASK_SHORT,
)

RERUN_EXPERIMENTS: List[Dict[str, Any]] = [
    # GPU 0: 2 TT (PPO, fast) + 1 Residual TF
    {'algo': 'ppo',      'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 0},
    {'algo': 'ppo',      'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 0},
    {'algo': 'residual', 'task': 'terrain_following',    'diff': 'calm',     'gpu': 0},
    # GPU 1: 2 TT (SAC, slow) + 1 Residual TF
    {'algo': 'sac',      'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 1},
    {'algo': 'sac',      'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 1},
    {'algo': 'residual', 'task': 'terrain_following',    'diff': 'moderate', 'gpu': 1},
    # GPU 2: 2 Residual TT
    {'algo': 'residual', 'task': 'trajectory_tracking',  'diff': 'calm',     'gpu': 2},
    {'algo': 'residual', 'task': 'trajectory_tracking',  'diff': 'moderate', 'gpu': 2},
]


def main():
    parser = argparse.ArgumentParser(description='Rerun fixed experiments')
    parser.add_argument('--gpu-id', type=int, required=True, choices=[0, 1, 2])
    parser.add_argument('--timesteps', type=int, default=2_000_000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str,
                        default='experiments/output/benchmark_rerun')
    parser.add_argument('--n-envs-ppo', type=int, default=32)
    parser.add_argument('--n-envs-sac', type=int, default=16)
    parser.add_argument('--quick', action='store_true',
                        help='Smoke-test: 1000 steps, 2 envs')
    args = parser.parse_args()

    if args.quick:
        args.timesteps = 1000
        args.n_envs_ppo = 2
        args.n_envs_sac = 2

    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    queue = [e for e in RERUN_EXPERIMENTS if e['gpu'] == args.gpu_id]
    if not queue:
        print(f"No experiments assigned to GPU {args.gpu_id}")
        return

    print(f"\n{'#'*70}")
    print(f"  Rerun Fixed Experiments — GPU {args.gpu_id}")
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

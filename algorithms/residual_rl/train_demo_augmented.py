#!/usr/bin/env python3
"""
Demo-Augmented RL training (PID "training wheels" approach).

Pre-fills the SAC replay buffer with PID demonstration data before
starting online training.  This gives the RL agent a warm start
from expert behaviour without modifying the policy architecture.

Reference: OCEANS 2025 AUV docking "training wheels" approach.

Usage:
    # Collect PID data first
    python residual_rl/collect_pid_data.py \
        --task path_following \
        --config path_following/curriculum/beginner \
        --controller pid --episodes 200 \
        --output data/pid_rollouts/pf_beginner.npz

    # Train with demo-augmented buffer
    python residual_rl/train_demo_augmented.py \
        --task path_following \
        --config path_following/curriculum/beginner \
        --demo-data data/pid_rollouts/pf_beginner.npz \
        --timesteps 500000
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.config import Config
from gym_ocean.envs import (
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
)

TASK_ENV_MAP = {
    'path_following': PathFollowingEnv,
    'hover': HoverEnv,
    'trajectory_tracking': TrajectoryTrackingEnv,
    'docking': DockingEnv,
}


def make_env(task, config_preset, seed, rank=0, log_dir=None):
    def _init():
        config = Config.from_yaml(config_preset)
        env = TASK_ENV_MAP[task](env_config=config)
        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def prefill_buffer(model, demo_path: str, max_transitions: Optional[int] = None):
    """Load PID demo data and insert into SAC's replay buffer."""
    data = np.load(demo_path)
    obs = data['observations']
    acts = data['actions']
    rews = data['rewards']
    next_obs = data['next_observations']
    terminals = data['terminals']

    n = len(obs)
    if max_transitions and max_transitions < n:
        idx = np.random.choice(n, max_transitions, replace=False)
        obs, acts, rews, next_obs, terminals = (
            obs[idx], acts[idx], rews[idx], next_obs[idx], terminals[idx],
        )
        n = max_transitions

    buf = model.replay_buffer
    for i in range(n):
        infos = [{}]
        buf.add(
            obs=obs[i:i+1],
            next_obs=next_obs[i:i+1],
            action=acts[i:i+1],
            reward=np.array([rews[i]]),
            done=np.array([terminals[i]]),
            infos=infos,
        )

    print(f"Pre-filled replay buffer with {n} demo transitions "
          f"(buffer size: {buf.pos}/{buf.buffer_size})")


def train(args):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"demo_aug_{args.task}_sac_{timestamp}"
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    print(f"{'='*60}")
    print(f"Demo-Augmented RL Training")
    print(f"{'='*60}")
    print(f"  Task:         {args.task}")
    print(f"  Config:       {args.config}")
    print(f"  Demo data:    {args.demo_data}")
    print(f"  Timesteps:    {args.timesteps:,}")
    print(f"  N envs:       {args.n_envs}")
    print(f"  Output:       {output_dir}")
    print(f"{'='*60}")

    if args.n_envs > 1:
        train_env = SubprocVecEnv([
            make_env(args.task, args.config, args.seed, rank=i, log_dir=str(log_dir))
            for i in range(args.n_envs)
        ])
    else:
        train_env = DummyVecEnv([
            make_env(args.task, args.config, args.seed, rank=0, log_dir=str(log_dir))
        ])

    eval_env = DummyVecEnv([
        make_env(args.task, args.config, args.seed + 1000, rank=0)
    ])

    policy_kwargs = dict(net_arch=[256, 256])
    model = SAC(
        'MlpPolicy',
        train_env,
        learning_rate=3e-4,
        buffer_size=300_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef='auto',
        learning_starts=0,  # start learning immediately with demo data
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=str(output_dir / 'tb_logs'),
        seed=args.seed,
    )

    if args.demo_data:
        prefill_buffer(model, args.demo_data, args.max_demo_transitions)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / 'best_model'),
        log_path=str(output_dir / 'eval_logs'),
        eval_freq=max(args.timesteps // 20, 5000),
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.timesteps // 10, 10000),
        save_path=str(output_dir / 'checkpoints'),
        name_prefix='demo_aug',
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    final_path = output_dir / 'final_model'
    model.save(str(final_path))
    print(f"\nTraining complete. Final model: {final_path}")

    train_env.close()
    eval_env.close()


def main():
    parser = argparse.ArgumentParser(description='Demo-Augmented RL Training')
    parser.add_argument('--task', default='path_following',
                        choices=list(TASK_ENV_MAP.keys()))
    parser.add_argument('--config', default='path_following/curriculum/beginner')
    parser.add_argument('--demo-data', default=None,
                        help='Path to PID demo .npz file')
    parser.add_argument('--max-demo-transitions', type=int, default=None,
                        help='Max transitions to load from demo file')
    parser.add_argument('--timesteps', type=int, default=500_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default='results/demo_augmented')
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()

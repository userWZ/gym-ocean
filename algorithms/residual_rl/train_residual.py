#!/usr/bin/env python3
"""
Train a residual RL policy on top of a PID/LOS baseline controller.

The RL agent learns a residual correction Δu; the executed action is:
    u = u_baseline + scale × Δu

Usage:
    # Basic training
    python residual_rl/train_residual.py \\
        --task terrain_following \\
        --config terrain_following/curriculum/stage1_basic

    # With custom residual scale
    python residual_rl/train_residual.py \\
        --task terrain_following \\
        --config terrain_following/curriculum/stage3_rocky \\
        --scale 0.3 --timesteps 1000000

    # Continue from pre-trained model
    python residual_rl/train_residual.py \\
        --pretrained results/residual_rl/.../best_model.zip \\
        --config terrain_following/curriculum/stage3_rocky

    # Ablation: pure RL baseline (scale=1.0, no baseline augmentation)
    python residual_rl/train_residual.py \\
        --scale 1.0 --no-augment-obs
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

OUTPUT_ROOT = Path(__file__).parent / 'output'

from stable_baselines3 import PPO, SAC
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
    TerrainFollowingEnv,
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
)
from gym_ocean.envs.wrappers.residual import wrap_residual_rl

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

ALGORITHMS = {
    'ppo': PPO,
    'sac': SAC,
}


def make_env(
    task: str,
    config_preset: str,
    baseline_name: str,
    residual_scale: float,
    augment_obs: bool,
    residual_penalty: float,
    seed: int,
    rank: int = 0,
    log_dir: Optional[str] = None,
    mode: str = 'additive',
    gate_init_beta: float = -2.0,
):
    """Factory for creating a monitored residual-RL environment."""

    def _init():
        config = Config.from_yaml(config_preset)
        env_cls = TASK_ENV_MAP[task]
        env = env_cls(env_config=config)

        env = wrap_residual_rl(
            env,
            baseline_name=baseline_name,
            residual_scale=residual_scale,
            augment_obs=augment_obs,
            residual_penalty=residual_penalty,
            mode=mode,
            gate_init_beta=gate_init_beta,
        )

        if log_dir:
            env = Monitor(env, filename=str(Path(log_dir) / f'env_{rank}'))
        else:
            env = Monitor(env)

        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def train(args):
    # Resolve controller name
    if args.controller == 'auto':
        args.controller = TASK_DEFAULT_CONTROLLER.get(args.task, 'pid')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = (
        f"residual_{args.task}_{args.algorithm}"
        f"_{args.mode}_s{args.scale}_{timestamp}"
    )
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    print(f"{'='*60}")
    print(f"Residual RL Training")
    print(f"{'='*60}")
    print(f"  Task:            {args.task}")
    print(f"  Config:          {args.config}")
    print(f"  Baseline:        {args.controller}")
    print(f"  Mode:            {args.mode}")
    print(f"  Residual scale:  {args.scale}")
    print(f"  Algorithm:       {args.algorithm}")
    print(f"  Timesteps:       {args.timesteps:,}")
    print(f"  N envs:          {args.n_envs}")
    print(f"  Augment obs:     {args.augment_obs}")
    print(f"  Residual penalty:{args.residual_penalty}")
    print(f"  Gate init beta:  {args.gate_init_beta}")
    print(f"  Output:          {output_dir}")
    print(f"{'='*60}")

    env_kwargs = dict(
        task=args.task,
        config_preset=args.config,
        baseline_name=args.controller,
        residual_scale=args.scale,
        augment_obs=args.augment_obs,
        residual_penalty=args.residual_penalty,
        mode=args.mode,
        gate_init_beta=args.gate_init_beta,
    )

    # Vectorized training environments
    if args.n_envs > 1:
        train_env = SubprocVecEnv([
            make_env(**env_kwargs, seed=args.seed, rank=i, log_dir=str(log_dir))
            for i in range(args.n_envs)
        ])
    else:
        train_env = DummyVecEnv([
            make_env(**env_kwargs, seed=args.seed, rank=0, log_dir=str(log_dir))
        ])

    # Evaluation environment (single, no subproc)
    eval_env = DummyVecEnv([
        make_env(**env_kwargs, seed=args.seed + 1000, rank=0)
    ])

    # Callbacks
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
        name_prefix='residual',
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # Create or load model
    algo_cls = ALGORITHMS[args.algorithm]

    policy_kwargs = dict(net_arch=[256, 256])
    if args.mode == 'adaptive':
        from gym_ocean.envs.wrappers.residual.gating import AdaptiveResidualExtractor
        action_dim = train_env.action_space.shape[0]
        policy_kwargs = dict(
            features_extractor_class=AdaptiveResidualExtractor,
            features_extractor_kwargs=dict(
                baseline_action_dim=action_dim,
                hidden_dim=64,
                feature_dim=64,
                init_beta=args.gate_init_beta,
            ),
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        )

    if args.pretrained:
        print(f"Loading pre-trained model: {args.pretrained}")
        model = algo_cls.load(args.pretrained, env=train_env)
    else:
        if args.algorithm == 'ppo':
            model = algo_cls(
                'MlpPolicy',
                train_env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs=policy_kwargs,
                verbose=1,
                tensorboard_log=str(output_dir / 'tb_logs'),
                seed=args.seed,
            )
        else:  # sac
            model = algo_cls(
                'MlpPolicy',
                train_env,
                learning_rate=3e-4,
                buffer_size=300_000,
                batch_size=256,
                gamma=0.99,
                tau=0.005,
                ent_coef='auto',
                policy_kwargs=policy_kwargs,
                verbose=1,
                tensorboard_log=str(output_dir / 'tb_logs'),
                seed=args.seed,
            )

    # Train
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    # Save final model
    final_path = output_dir / 'final_model'
    model.save(str(final_path))
    print(f"\nTraining complete. Final model: {final_path}")

    train_env.close()
    eval_env.close()


def main():
    parser = argparse.ArgumentParser(description='Residual RL Training')
    parser.add_argument('--task', default='path_following',
                        choices=list(TASK_ENV_MAP.keys()))
    parser.add_argument('--config', default='path_following/curriculum/beginner')
    parser.add_argument('--controller', default='auto',
                        help='Baseline controller name or "auto" to pick per task')
    parser.add_argument('--mode', default='additive',
                        choices=['additive', 'adaptive'],
                        help='Residual mode: additive or adaptive (gating)')
    parser.add_argument('--scale', type=float, default=0.3,
                        help='Residual scale factor (additive mode)')
    parser.add_argument('--gate-init-beta', type=float, default=-2.0,
                        help='Initial gating bias (adaptive mode)')
    parser.add_argument('--algorithm', default='ppo', choices=['ppo', 'sac'])
    parser.add_argument('--timesteps', type=int, default=500_000)
    parser.add_argument('--n-envs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pretrained', default=None,
                        help='Path to pre-trained model .zip')
    parser.add_argument('--augment-obs', action='store_true', default=True)
    parser.add_argument('--no-augment-obs', dest='augment_obs',
                        action='store_false')
    parser.add_argument('--residual-penalty', type=float, default=0.0)
    parser.add_argument('--output-dir', default=str(OUTPUT_ROOT))
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()

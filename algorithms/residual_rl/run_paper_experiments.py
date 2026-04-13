#!/usr/bin/env python3
"""
Run all experiments for the Residual RL paper.

Methods (5):
  PID       - Classical PID/LOS baseline (evaluation only, no training)
  PPO       - Pure PPO from scratch
  Res-PPO   - Residual PPO (additive, scale=0.3)
  AR-PPO    - Adaptive Residual PPO (gating network)
  DA-PPO    - Demo-Augmented PPO (pretrained from PID demonstrations)

Tasks (3) x Difficulties (3):
  PathFollowing:       pf_calm, pf_moderate, pf_rough
  TrajectoryTracking:  tt_calm, tt_moderate, tt_rough
  Docking:             dock_calm, dock_moderate, dock_rough

Usage:
    # Run all experiments
    python residual_rl/run_paper_experiments.py --all

    # Run specific task
    python residual_rl/run_paper_experiments.py --task path_following

    # Run specific method
    python residual_rl/run_paper_experiments.py --method ppo

    # Run specific difficulty
    python residual_rl/run_paper_experiments.py --difficulty calm

    # Run PID evaluation only
    python residual_rl/run_paper_experiments.py --method pid

    # Quick test (reduced timesteps)
    python residual_rl/run_paper_experiments.py --task path_following --difficulty calm --quick
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


TASKS = {
    'path_following': {
        'configs': {
            'calm': 'residual_rl/pf_calm',
            'moderate': 'residual_rl/pf_moderate',
            'rough': 'residual_rl/pf_rough',
        },
        'baseline': 'pid',
        'env_cls': 'PathFollowingEnv',
    },
    'hover': {
        'configs': {
            'calm': 'residual_rl/hover_calm',
            'moderate': 'residual_rl/hover_moderate',
            'rough': 'residual_rl/hover_strong',
        },
        'baseline': 'hover_pid',
        'env_cls': 'HoverEnv',
    },
    'trajectory_tracking': {
        'configs': {
            'calm': 'residual_rl/tt_calm',
            'moderate': 'residual_rl/tt_moderate',
            'rough': 'residual_rl/tt_rough',
        },
        'baseline': 'trajectory_tracking',
        'env_cls': 'TrajectoryTrackingEnv',
    },
    'terrain_following': {
        'configs': {
            'calm': 'residual_rl/tf_calm',
            'moderate': 'residual_rl/tf_moderate',
        },
        'baseline': 'los_pid',
        'env_cls': 'TerrainFollowingEnv',
    },
}

TIMESTEPS = {
    'calm': 1_000_000,
    'moderate': 1_000_000,
    'rough': 1_500_000,
}

TIMESTEPS_QUICK = {
    'calm': 50_000,
    'moderate': 50_000,
    'rough': 100_000,
}

N_EVAL_EPISODES = 50
N_EVAL_EPISODES_QUICK = 10
N_ENVS = 4


def evaluate_pid(task: str, config_name: str, baseline_name: str,
                 n_episodes: int, output_dir: Path) -> Dict:
    """Evaluate the PID baseline controller (no training needed)."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from gym_ocean.envs.wrappers.residual.baseline_adapters import create_baseline_controller

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }

    cfg = Config.from_yaml(config_name)
    env_cls = env_map[task]
    controller = create_baseline_controller(baseline_name)

    results = []
    for ep in range(n_episodes):
        env = env_cls(env_config=cfg)
        obs, info = env.reset(seed=ep * 17)
        controller.reset()

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = controller.compute_action(env)
            action = np.asarray(action, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

        results.append({
            'episode': ep,
            'reward': float(total_reward),
            'steps': int(steps),
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            'success': bool(terminated),
        })
        env.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'pid_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    rewards = [r['reward'] for r in results]
    successes = [r['success'] for r in results]
    lengths = [r['steps'] for r in results]

    summary = {
        'method': 'PID',
        'task': task,
        'config': config_name,
        'n_episodes': n_episodes,
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'success_rate': float(np.mean(successes)),
        'ep_length_mean': float(np.mean(lengths)),
    }

    with open(output_dir / 'pid_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    return summary


def train_ppo(task: str, config_name: str, timesteps: int,
              output_dir: Path, seed: int = 42) -> Path:
    """Train pure PPO (no residual)."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.utils import set_random_seed

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }
    env_cls = env_map[task]

    def make_env(rank):
        def _init():
            cfg = Config.from_yaml(config_name)
            env = env_cls(env_config=cfg)
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        set_random_seed(seed + rank)
        return _init

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    if N_ENVS > 1:
        train_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    else:
        train_env = DummyVecEnv([make_env(0)])

    eval_env = DummyVecEnv([make_env(1000)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / 'best_model'),
        log_path=str(output_dir / 'eval_logs'),
        eval_freq=max(timesteps // (20 * N_ENVS), 2500),
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(timesteps // (10 * N_ENVS), 5000),
        save_path=str(output_dir / 'checkpoints'),
        name_prefix='ppo',
    )

    model = PPO(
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
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=str(output_dir / 'tb_logs'),
        seed=seed,
    )

    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=True,
    )
    model.save(str(output_dir / 'final_model'))

    train_env.close()
    eval_env.close()
    return output_dir / 'final_model.zip'


def train_residual(task: str, config_name: str, baseline_name: str,
                   mode: str, timesteps: int, output_dir: Path,
                   seed: int = 42, scale: float = 0.3,
                   gate_init_beta: float = -2.0) -> Path:
    """Train residual PPO (additive or adaptive mode)."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from gym_ocean.envs.wrappers.residual import wrap_residual_rl
    from gym_ocean.envs.wrappers.residual.gating import AdaptiveResidualExtractor
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.utils import set_random_seed

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }
    env_cls = env_map[task]

    def make_env(rank):
        def _init():
            cfg = Config.from_yaml(config_name)
            env = env_cls(env_config=cfg)
            env = wrap_residual_rl(
                env,
                baseline_name=baseline_name,
                residual_scale=scale,
                augment_obs=True,
                mode=mode,
                gate_init_beta=gate_init_beta,
            )
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        set_random_seed(seed + rank)
        return _init

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    if N_ENVS > 1:
        train_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    else:
        train_env = DummyVecEnv([make_env(0)])

    eval_env = DummyVecEnv([make_env(1000)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / 'best_model'),
        log_path=str(output_dir / 'eval_logs'),
        eval_freq=max(timesteps // (20 * N_ENVS), 2500),
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(timesteps // (10 * N_ENVS), 5000),
        save_path=str(output_dir / 'checkpoints'),
        name_prefix='residual',
    )

    policy_kwargs = dict(net_arch=[256, 256])
    if mode == 'adaptive':
        action_dim = train_env.action_space.shape[0]
        policy_kwargs = dict(
            features_extractor_class=AdaptiveResidualExtractor,
            features_extractor_kwargs=dict(
                baseline_action_dim=action_dim,
                hidden_dim=64,
                feature_dim=64,
                init_beta=gate_init_beta,
            ),
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        )

    model = PPO(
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
        seed=seed,
    )

    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=True,
    )
    model.save(str(output_dir / 'final_model'))

    train_env.close()
    eval_env.close()
    return output_dir / 'final_model.zip'


def evaluate_trained_model(task: str, config_name: str, model_path: Path,
                           baseline_name: Optional[str], mode: Optional[str],
                           method_name: str, n_episodes: int,
                           output_dir: Path, scale: float = 0.3,
                           gate_init_beta: float = -2.0) -> Dict:
    """Evaluate a trained SB3 model."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from gym_ocean.envs.wrappers.residual import wrap_residual_rl
    from stable_baselines3 import PPO

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }
    env_cls = env_map[task]

    model = PPO.load(str(model_path))

    results = []
    for ep in range(n_episodes):
        cfg = Config.from_yaml(config_name)
        env = env_cls(env_config=cfg)

        if baseline_name and mode:
            env = wrap_residual_rl(
                env,
                baseline_name=baseline_name,
                residual_scale=scale,
                augment_obs=True,
                mode=mode,
                gate_init_beta=gate_init_beta,
            )

        obs, info = env.reset(seed=ep * 31)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False
        gate_values = []

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            if 'gate_value' in info:
                gate_values.append(info['gate_value'])

        ep_result = {
            'episode': ep,
            'reward': float(total_reward),
            'steps': int(steps),
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            'success': bool(terminated),
        }
        if gate_values:
            ep_result['mean_gate'] = float(np.mean(gate_values))
        results.append(ep_result)
        env.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f'{method_name.lower().replace("-", "_")}_results.json'
    with open(output_dir / fname, 'w') as f:
        json.dump(results, f, indent=2)

    rewards = [r['reward'] for r in results]
    successes = [r['success'] for r in results]
    lengths = [r['steps'] for r in results]

    summary = {
        'method': method_name,
        'task': task,
        'config': config_name,
        'n_episodes': n_episodes,
        'reward_mean': float(np.mean(rewards)),
        'reward_std': float(np.std(rewards)),
        'success_rate': float(np.mean(successes)),
        'ep_length_mean': float(np.mean(lengths)),
    }
    if any('mean_gate' in r for r in results):
        gates = [r.get('mean_gate', 0) for r in results]
        summary['gate_mean'] = float(np.mean(gates))

    fname_s = f'{method_name.lower().replace("-", "_")}_summary.json'
    with open(output_dir / fname_s, 'w') as f:
        json.dump(summary, f, indent=2)

    return summary


def run_experiment(task: str, difficulty: str, method: str,
                   quick: bool = False, seed: int = 42) -> Dict:
    """Run a single experiment (train + evaluate)."""
    task_info = TASKS[task]
    config_name = task_info['configs'][difficulty]
    baseline_name = task_info['baseline']

    ts_map = TIMESTEPS_QUICK if quick else TIMESTEPS
    timesteps = ts_map[difficulty]
    n_eval = N_EVAL_EPISODES_QUICK if quick else N_EVAL_EPISODES

    base_dir = Path('results/residual_rl_paper')
    exp_dir = base_dir / task / difficulty / method

    print(f"\n{'#'*70}")
    print(f"  Experiment: {task} / {difficulty} / {method}")
    print(f"  Config: {config_name}")
    print(f"  Timesteps: {timesteps:,}")
    print(f"  Output: {exp_dir}")
    print(f"{'#'*70}\n")

    start_time = time.time()

    if method == 'pid':
        summary = evaluate_pid(task, config_name, baseline_name, n_eval, exp_dir)

    elif method == 'ppo':
        model_path = train_ppo(task, config_name, timesteps, exp_dir, seed=seed)
        summary = evaluate_trained_model(
            task, config_name, model_path, None, None,
            'PPO', n_eval, exp_dir
        )

    elif method == 'res_ppo':
        model_path = train_residual(
            task, config_name, baseline_name, 'additive',
            timesteps, exp_dir, seed=seed, scale=0.3
        )
        summary = evaluate_trained_model(
            task, config_name, model_path, baseline_name, 'additive',
            'Res-PPO', n_eval, exp_dir, scale=0.3
        )

    elif method == 'ar_ppo':
        model_path = train_residual(
            task, config_name, baseline_name, 'adaptive',
            timesteps, exp_dir, seed=seed
        )
        summary = evaluate_trained_model(
            task, config_name, model_path, baseline_name, 'adaptive',
            'AR-PPO', n_eval, exp_dir
        )

    elif method == 'da_ppo':
        pid_data_dir = base_dir / task / difficulty / 'pid_demos'
        collect_pid_demos(task, config_name, baseline_name, pid_data_dir,
                          n_episodes=100 if not quick else 20)
        model_path = train_da_ppo(
            task, config_name, pid_data_dir, timesteps, exp_dir, seed=seed
        )
        summary = evaluate_trained_model(
            task, config_name, model_path, None, None,
            'DA-PPO', n_eval, exp_dir
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    elapsed = time.time() - start_time
    summary['elapsed_seconds'] = elapsed
    print(f"\n  Result: reward={summary['reward_mean']:.2f}±{summary['reward_std']:.2f}, "
          f"success={summary['success_rate']:.1%}, "
          f"time={elapsed:.0f}s")

    return summary


def collect_pid_demos(task: str, config_name: str, baseline_name: str,
                      output_dir: Path, n_episodes: int = 100):
    """Collect PID demonstration trajectories for DA-PPO."""
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from gym_ocean.envs.wrappers.residual.baseline_adapters import create_baseline_controller

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }
    env_cls = env_map[task]
    output_dir.mkdir(parents=True, exist_ok=True)

    all_obs, all_actions, all_rewards = [], [], []
    controller = create_baseline_controller(baseline_name)

    for ep in range(n_episodes):
        cfg = Config.from_yaml(config_name)
        env = env_cls(env_config=cfg)
        obs, _ = env.reset(seed=ep * 13)
        controller.reset()

        ep_obs, ep_actions, ep_rewards = [], [], []
        terminated, truncated = False, False

        while not (terminated or truncated):
            action = controller.compute_action(env)
            action = np.asarray(action, dtype=np.float32)
            ep_obs.append(obs.copy())
            ep_actions.append(action.copy())
            obs, reward, terminated, truncated, info = env.step(action)
            ep_rewards.append(reward)

        all_obs.extend(ep_obs)
        all_actions.extend(ep_actions)
        all_rewards.extend(ep_rewards)
        env.close()

    np.savez(
        output_dir / 'pid_demos.npz',
        observations=np.array(all_obs),
        actions=np.array(all_actions),
        rewards=np.array(all_rewards),
    )
    print(f"  Collected {len(all_obs)} PID demo transitions from {n_episodes} episodes")


def train_da_ppo(task: str, config_name: str, demo_dir: Path,
                 timesteps: int, output_dir: Path, seed: int = 42) -> Path:
    """Train DA-PPO: PPO with behavioral cloning pre-training from PID demos."""
    import torch
    import torch.nn as nn
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv, HoverEnv, TrajectoryTrackingEnv, DockingEnv, TerrainFollowingEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.utils import set_random_seed

    env_map = {
        'path_following': PathFollowingEnv,
        'hover': HoverEnv,
        'trajectory_tracking': TrajectoryTrackingEnv,
        'terrain_following': TerrainFollowingEnv,
        'docking': DockingEnv,
    }
    env_cls = env_map[task]

    def make_env(rank):
        def _init():
            cfg = Config.from_yaml(config_name)
            env = env_cls(env_config=cfg)
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        set_random_seed(seed + rank)
        return _init

    output_dir.mkdir(parents=True, exist_ok=True)

    if N_ENVS > 1:
        train_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    else:
        train_env = DummyVecEnv([make_env(0)])

    eval_env = DummyVecEnv([make_env(1000)])

    model = PPO(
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
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=str(output_dir / 'tb_logs'),
        seed=seed,
    )

    demos = np.load(demo_dir / 'pid_demos.npz')
    demo_obs = torch.tensor(demos['observations'], dtype=torch.float32)
    demo_actions = torch.tensor(demos['actions'], dtype=torch.float32)

    print(f"  BC pre-training on {len(demo_obs)} transitions...")
    bc_epochs = 50
    bc_batch = 256
    bc_optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)

    for epoch in range(bc_epochs):
        indices = torch.randperm(len(demo_obs))
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(demo_obs), bc_batch):
            batch_idx = indices[i:i + bc_batch]
            obs_batch = demo_obs[batch_idx]
            act_batch = demo_actions[batch_idx]

            predicted = model.policy.get_distribution(obs_batch).distribution.mean
            loss = nn.MSELoss()(predicted, act_batch)

            bc_optimizer.zero_grad()
            loss.backward()
            bc_optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 10 == 0:
            print(f"    BC epoch {epoch+1}/{bc_epochs}: loss={total_loss/n_batches:.4f}")

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / 'best_model'),
        log_path=str(output_dir / 'eval_logs'),
        eval_freq=max(timesteps // (20 * N_ENVS), 2500),
        n_eval_episodes=10,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(timesteps // (10 * N_ENVS), 5000),
        save_path=str(output_dir / 'checkpoints'),
        name_prefix='da_ppo',
    )

    model.learn(
        total_timesteps=timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=True,
    )
    model.save(str(output_dir / 'final_model'))

    train_env.close()
    eval_env.close()
    return output_dir / 'final_model.zip'


def main():
    parser = argparse.ArgumentParser(description='Run Residual RL paper experiments')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--task', nargs='+', default=None,
                        choices=list(TASKS.keys()),
                        help='Tasks to run')
    parser.add_argument('--difficulty', nargs='+', default=None,
                        choices=['calm', 'moderate', 'rough'])
    parser.add_argument('--method', nargs='+', default=None,
                        choices=['pid', 'ppo', 'res_ppo', 'ar_ppo', 'da_ppo'])
    parser.add_argument('--quick', action='store_true',
                        help='Reduced timesteps for quick testing')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    tasks = args.task or list(TASKS.keys())
    difficulties = args.difficulty or ['calm', 'moderate', 'rough']
    methods = args.method or ['pid', 'ppo', 'res_ppo', 'ar_ppo', 'da_ppo']

    if args.all:
        tasks = list(TASKS.keys())
        difficulties = ['calm', 'moderate', 'rough']
        methods = ['pid', 'ppo', 'res_ppo', 'ar_ppo', 'da_ppo']

    all_summaries = []
    total_start = time.time()

    print(f"\n{'='*70}")
    print(f"  RESIDUAL RL PAPER EXPERIMENTS")
    print(f"  Tasks: {tasks}")
    print(f"  Difficulties: {difficulties}")
    print(f"  Methods: {methods}")
    print(f"  Quick mode: {args.quick}")
    print(f"{'='*70}")

    n_experiments = len(tasks) * len(difficulties) * len(methods)
    print(f"  Total experiments: {n_experiments}")

    exp_idx = 0
    for task in tasks:
        for difficulty in difficulties:
            for method in methods:
                exp_idx += 1
                print(f"\n  [{exp_idx}/{n_experiments}]")
                try:
                    summary = run_experiment(
                        task, difficulty, method,
                        quick=args.quick, seed=args.seed,
                    )
                    all_summaries.append(summary)
                except Exception as e:
                    print(f"  [ERROR] {task}/{difficulty}/{method}: {e}")
                    import traceback
                    traceback.print_exc()
                    all_summaries.append({
                        'method': method,
                        'task': task,
                        'difficulty': difficulty,
                        'error': str(e),
                    })

    total_elapsed = time.time() - total_start

    results_dir = Path('results/residual_rl_paper')
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(results_dir / f'all_summaries_{timestamp}.json', 'w') as f:
        json.dump(all_summaries, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  ALL EXPERIMENTS COMPLETE")
    print(f"  Total time: {total_elapsed/3600:.1f} hours")
    print(f"  Results saved to: {results_dir}")
    print(f"{'='*70}")

    print(f"\n{'Method':<12} {'Task':<22} {'Reward':>10} {'Success':>10}")
    print("-" * 60)
    for s in all_summaries:
        if 'error' not in s:
            config_short = s.get('config', '').split('/')[-1]
            print(f"{s['method']:<12} {s['task']}/{config_short:<15} "
                  f"{s['reward_mean']:>10.1f} {s['success_rate']:>9.1%}")


if __name__ == '__main__':
    main()

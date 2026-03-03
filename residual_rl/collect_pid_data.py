#!/usr/bin/env python3
"""
Collect offline data by running a PID/LOS baseline controller.

The resulting dataset can be used for:
  1. Behaviour Cloning pre-training of the residual policy
  2. Offline RL pre-training (Cal-QL / IQL)
  3. Baseline performance evaluation

Saved format (npz):
    observations, actions, rewards, next_observations, terminals, truncateds

Usage:
    python residual_rl/collect_pid_data.py \\
        --task terrain_following \\
        --config terrain_following/curriculum/stage1_basic \\
        --controller los_pid \\
        --episodes 500 \\
        --output data/pid_rollouts/terrain_stage1.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean.config import Config
from gym_ocean.envs import (
    TerrainFollowingEnv,
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
)
from gym_ocean.envs.wrappers.residual import create_baseline_controller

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


def collect(
    task: str,
    config_preset: str,
    controller_name: str,
    controller_config: dict | None,
    n_episodes: int,
    output_path: str,
    seed: int = 42,
) -> dict:
    """Run the baseline controller and store transitions."""

    config = Config.from_yaml(config_preset)
    env_cls = TASK_ENV_MAP[task]
    env = env_cls(env_config=config)

    controller = create_baseline_controller(controller_name, controller_config)

    observations, actions, rewards = [], [], []
    next_observations, terminals, truncateds = [], [], []

    episode_returns: list[float] = []
    episode_lengths: list[int] = []

    np.random.seed(seed)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        controller.reset()
        ep_return = 0.0
        ep_len = 0

        done = False
        while not done:
            action = controller.compute_action(env)
            next_obs, reward, terminated, truncated, info = env.step(action)

            observations.append(obs)
            actions.append(action)
            rewards.append(reward)
            next_observations.append(next_obs)
            terminals.append(terminated)
            truncateds.append(truncated)

            obs = next_obs
            ep_return += reward
            ep_len += 1
            done = terminated or truncated

        episode_returns.append(ep_return)
        episode_lengths.append(ep_len)

        if (ep + 1) % 50 == 0 or ep == 0:
            mean_ret = np.mean(episode_returns[-50:])
            mean_len = np.mean(episode_lengths[-50:])
            print(
                f"Episode {ep + 1}/{n_episodes}  "
                f"mean_return={mean_ret:.1f}  mean_len={mean_len:.0f}"
            )

    env.close()

    dataset = {
        'observations': np.array(observations, dtype=np.float32),
        'actions': np.array(actions, dtype=np.float32),
        'rewards': np.array(rewards, dtype=np.float32),
        'next_observations': np.array(next_observations, dtype=np.float32),
        'terminals': np.array(terminals, dtype=bool),
        'truncateds': np.array(truncateds, dtype=bool),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), **dataset)

    n_transitions = len(rewards)
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"\nSaved {n_transitions} transitions to {out} ({size_mb:.1f} MB)")
    print(f"Episodes: {n_episodes}")
    print(f"Mean return: {np.mean(episode_returns):.1f} ± {np.std(episode_returns):.1f}")
    print(f"Mean length: {np.mean(episode_lengths):.0f}")

    return {
        'n_transitions': n_transitions,
        'episode_returns': episode_returns,
        'episode_lengths': episode_lengths,
    }


def main():
    parser = argparse.ArgumentParser(description='Collect PID baseline data')
    parser.add_argument('--task', default='path_following',
                        choices=list(TASK_ENV_MAP.keys()))
    parser.add_argument('--config', default='path_following/curriculum/beginner',
                        help='Config preset path')
    parser.add_argument('--controller', default='auto',
                        help='Baseline controller name or "auto"')
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--output', default='data/pid_rollouts/terrain_stage1.npz')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.controller == 'auto':
        args.controller = TASK_DEFAULT_CONTROLLER.get(args.task, 'pid')

    t0 = time.time()
    collect(
        task=args.task,
        config_preset=args.config,
        controller_name=args.controller,
        controller_config=None,
        n_episodes=args.episodes,
        output_path=args.output,
        seed=args.seed,
    )
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Render real trajectories comparing PID, Pure PPO, and Res-PPO.

Saves 3D rendered frames and trajectory plots for visual comparison.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from gym_ocean.config import Config
from gym_ocean.envs import HoverEnv, PathFollowingEnv, TerrainFollowingEnv, TrajectoryTrackingEnv
from gym_ocean.envs.wrappers.residual import wrap_residual_rl, create_baseline_controller

MULTI_TASK_DIR = project_root / 'algorithms' / 'residual_rl' / 'output' / 'paper'
OUT_DIR = project_root / 'algorithms' / 'residual_rl' / 'result' / 'renders'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def collect_trajectory(env, controller=None, model=None, max_steps=500):
    """Run one episode, recording positions and actions."""
    obs, _ = env.reset(seed=SEED)
    if controller:
        controller.reset()

    positions = []
    orientations = []
    actions_list = []
    rewards = []
    frames = []

    done = False
    step = 0
    while not done and step < max_steps:
        if controller:
            action = controller.compute_action(env)
        elif model:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        inner = env
        while hasattr(inner, 'env'):
            inner = inner.env
        state = getattr(inner, 'vehicle', None)
        if state is not None:
            state = state.state

        if state is not None:
            positions.append([state[0], state[1], state[2]])
            orientations.append([state[3], state[4], state[5]])

        actions_list.append(action.copy() if hasattr(action, 'copy') else np.array(action))
        rewards.append(reward)

        frame = env.render()
        if frame is not None and step % 10 == 0:
            frames.append((step, frame.copy()))

        step += 1

    total_reward = sum(rewards)
    return {
        'positions': np.array(positions) if positions else np.zeros((0, 3)),
        'orientations': np.array(orientations) if orientations else np.zeros((0, 3)),
        'actions': np.array(actions_list),
        'rewards': np.array(rewards),
        'total_reward': total_reward,
        'steps': step,
        'frames': frames,
    }


def get_waypoints(env):
    """Extract waypoints from the environment."""
    inner = env
    while hasattr(inner, 'env'):
        inner = inner.env
    wps = None
    if hasattr(inner, '_waypoints'):
        wps = inner._waypoints
    elif hasattr(inner, 'primary_task') and hasattr(inner.primary_task, '_path_follower'):
        pf = inner.primary_task._path_follower
        if hasattr(pf, '_waypoint_manager') and hasattr(pf._waypoint_manager, '_waypoints'):
            wps = pf._waypoint_manager._waypoints
    return wps


def render_3d_env_frames(task_name, method_name, traj, out_dir):
    """Save key 3D rendered frames."""
    frame_dir = out_dir / f'{task_name}_{method_name}_frames'
    frame_dir.mkdir(exist_ok=True)
    for step_idx, frame in traj['frames']:
        plt.imsave(str(frame_dir / f'frame_{step_idx:04d}.png'), frame)
    if traj['frames']:
        last_step, last_frame = traj['frames'][-1]
        plt.imsave(str(out_dir / f'{task_name}_{method_name}_final_3d.png'), last_frame)
    return len(traj['frames'])


def plot_trajectory_comparison(task_name, trajectories, waypoints, out_dir):
    """Plot 2D/3D trajectory comparison with waypoints."""
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(f'{task_name} — Trajectory Comparison', fontsize=16, fontweight='bold')

    colors = {'pid': '#607D8B', 'pure_ppo': '#E53935', 'res_ppo': '#1E88E5'}
    labels = {'pid': 'PID', 'pure_ppo': 'Pure PPO', 'res_ppo': 'Res-PPO'}

    # 1. 3D Trajectory
    ax3d = fig.add_subplot(231, projection='3d')
    if waypoints is not None and len(waypoints) > 0:
        wps = np.array(waypoints)
        ax3d.plot(wps[:, 1], wps[:, 0], -wps[:, 2], 'k--o', markersize=5, alpha=0.5, label='Waypoints')

    for method, traj in trajectories.items():
        pos = traj['positions']
        if len(pos) > 0:
            ax3d.plot(pos[:, 1], pos[:, 0], -pos[:, 2],
                     linewidth=2, color=colors[method], label=f"{labels[method]} (R={traj['total_reward']:.1f})")
            ax3d.scatter([pos[0, 1]], [pos[0, 0]], [-pos[0, 2]], marker='o', s=50, color=colors[method])
            ax3d.scatter([pos[-1, 1]], [pos[-1, 0]], [-pos[-1, 2]], marker='x', s=80, color=colors[method])

    ax3d.set_xlabel('East (m)')
    ax3d.set_ylabel('North (m)')
    ax3d.set_zlabel('Up (m)')
    ax3d.set_title('3D Trajectory')
    ax3d.legend(fontsize=8)

    # 2. XY (Top-down view)
    ax_xy = fig.add_subplot(232)
    if waypoints is not None and len(waypoints) > 0:
        wps = np.array(waypoints)
        ax_xy.plot(wps[:, 1], wps[:, 0], 'k--o', markersize=5, alpha=0.5, label='Waypoints')

    for method, traj in trajectories.items():
        pos = traj['positions']
        if len(pos) > 0:
            ax_xy.plot(pos[:, 1], pos[:, 0], linewidth=2, color=colors[method], label=labels[method])
            ax_xy.scatter([pos[0, 1]], [pos[0, 0]], marker='o', s=50, color=colors[method], zorder=5)
            ax_xy.scatter([pos[-1, 1]], [pos[-1, 0]], marker='x', s=80, color=colors[method], zorder=5)

    ax_xy.set_xlabel('East (m)')
    ax_xy.set_ylabel('North (m)')
    ax_xy.set_title('Top-Down View (XY)')
    ax_xy.legend(fontsize=8)
    ax_xy.set_aspect('equal', adjustable='datalim')
    ax_xy.grid(alpha=0.3)

    # 3. Depth profile
    ax_z = fig.add_subplot(233)
    for method, traj in trajectories.items():
        pos = traj['positions']
        if len(pos) > 0:
            t = np.arange(len(pos))
            ax_z.plot(t, -pos[:, 2], linewidth=2, color=colors[method], label=labels[method])

    ax_z.set_xlabel('Step')
    ax_z.set_ylabel('Depth (m, positive down)')
    ax_z.set_title('Depth Profile')
    ax_z.legend(fontsize=8)
    ax_z.grid(alpha=0.3)

    # 4. Cumulative reward
    ax_rew = fig.add_subplot(234)
    for method, traj in trajectories.items():
        cumrew = np.cumsum(traj['rewards'])
        ax_rew.plot(cumrew, linewidth=2, color=colors[method],
                   label=f"{labels[method]} (total={traj['total_reward']:.1f})")

    ax_rew.set_xlabel('Step')
    ax_rew.set_ylabel('Cumulative Reward')
    ax_rew.set_title('Reward Accumulation')
    ax_rew.legend(fontsize=8)
    ax_rew.grid(alpha=0.3)

    # 5. Actions
    ax_act = fig.add_subplot(235)
    method_to_show = 'res_ppo' if 'res_ppo' in trajectories else list(trajectories.keys())[0]
    acts = trajectories[method_to_show]['actions']
    if len(acts) > 0:
        act_labels = ['Thrust', 'Rudder', 'Elevator'] if acts.shape[1] >= 3 else [f'a{i}' for i in range(acts.shape[1])]
        for i in range(min(acts.shape[1], 3)):
            ax_act.plot(acts[:, i], linewidth=1.5, alpha=0.8, label=act_labels[i])
    ax_act.set_xlabel('Step')
    ax_act.set_ylabel('Action Value')
    ax_act.set_title(f'Actions ({labels[method_to_show]})')
    ax_act.legend(fontsize=8)
    ax_act.grid(alpha=0.3)

    # 6. Per-step reward
    ax_sr = fig.add_subplot(236)
    for method, traj in trajectories.items():
        ax_sr.plot(traj['rewards'], linewidth=1.5, color=colors[method], alpha=0.8, label=labels[method])
    ax_sr.set_xlabel('Step')
    ax_sr.set_ylabel('Reward')
    ax_sr.set_title('Per-Step Reward')
    ax_sr.legend(fontsize=8)
    ax_sr.grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / f'{task_name}_trajectory_comparison.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  Saved: {path}')


def run_task(task_name, env_cls, config_str, ctrl_name, has_model=True):
    """Run PID, Pure PPO, Res-PPO on one task and render."""
    print(f'\n{"=" * 60}')
    print(f'  Rendering: {task_name}')
    print(f'{"=" * 60}')

    trajectories = {}

    # --- PID ---
    print(f'  [PID] Running...')
    config = Config.from_yaml(config_str)
    env = env_cls(env_config=config, render_mode='rgb_array')
    ctrl = create_baseline_controller(ctrl_name)
    traj_pid = collect_trajectory(env, controller=ctrl)
    waypoints = get_waypoints(env)
    n_frames = render_3d_env_frames(task_name, 'pid', traj_pid, OUT_DIR)
    env.close()
    trajectories['pid'] = traj_pid
    print(f'    Return={traj_pid["total_reward"]:.1f}, Steps={traj_pid["steps"]}, Frames={n_frames}')

    # --- Pure PPO ---
    pure_model_path = (
        MULTI_TASK_DIR / task_name / 'moderate' / 'ppo' /
        'seed_42' / 'best_model' / 'best_model.zip'
    )
    if has_model and pure_model_path.exists():
        print(f'  [Pure PPO] Running...')
        config = Config.from_yaml(config_str)
        env = env_cls(env_config=config, render_mode='rgb_array')
        model = PPO.load(str(pure_model_path.with_suffix('')))
        traj_pure = collect_trajectory(env, model=model)
        render_3d_env_frames(task_name, 'pure_ppo', traj_pure, OUT_DIR)
        env.close()
        trajectories['pure_ppo'] = traj_pure
        print(f'    Return={traj_pure["total_reward"]:.1f}, Steps={traj_pure["steps"]}')

    # --- Res-PPO ---
    res_model_path = (
        MULTI_TASK_DIR / task_name / 'moderate' / 'res_ppo' /
        'seed_42' / 'best_model' / 'best_model.zip'
    )
    if has_model and res_model_path.exists():
        print(f'  [Res-PPO] Running...')
        config = Config.from_yaml(config_str)
        env = env_cls(env_config=config, render_mode='rgb_array')
        env_wrapped = wrap_residual_rl(
            env, baseline_name=ctrl_name,
            residual_scale=0.3, augment_obs=True, mode='additive',
        )
        model = PPO.load(str(res_model_path.with_suffix('')))
        traj_res = collect_trajectory(env_wrapped, model=model)
        render_3d_env_frames(task_name, 'res_ppo', traj_res, OUT_DIR)
        env.close()
        trajectories['res_ppo'] = traj_res
        print(f'    Return={traj_res["total_reward"]:.1f}, Steps={traj_res["steps"]}')

    # Plot comparison
    plot_trajectory_comparison(task_name, trajectories, waypoints, OUT_DIR)


def main():
    print(f'Output: {OUT_DIR}')

    run_task('path_following', PathFollowingEnv,
             'residual_rl/pf_moderate', 'pid')

    run_task('hover', HoverEnv,
             'residual_rl/hover_moderate', 'hover_pid')

    run_task('trajectory_tracking', TrajectoryTrackingEnv,
             'residual_rl/tt_moderate', 'trajectory_tracking')

    run_task('terrain_following', TerrainFollowingEnv,
             'residual_rl/tf_moderate', 'los_pid')

    print(f'\nAll renders saved to {OUT_DIR}')


if __name__ == '__main__':
    main()

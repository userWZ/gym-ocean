"""
Compare different methods: trajectories, control inputs, and tracking errors.

Usage:
    python experiments/safe_rl/analysis/compare_methods.py --model results/xxx/best_model.pt
    python experiments/safe_rl/analysis/compare_methods.py --model results/xxx/best_model.pt --baseline pid
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean import AUVEnv

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})


def collect_trajectory(
    env: AUVEnv,
    agent=None,
    controller=None,
    max_steps: int = 500,
    seed: int = 0,
) -> Dict:
    """
    Collect trajectory data from agent or controller.

    Args:
        env: Environment
        agent: RL agent (PPOLagrangian)
        controller: Classical controller
        max_steps: Maximum steps
        seed: Random seed

    Returns:
        Dictionary with trajectory data
    """
    obs, info = env.reset(seed=seed)

    data = {
        'positions': [],
        'attitudes': [],
        'velocities': [],
        'actions': [],
        'rewards': [],
        'times': [],
        'cross_track_errors': [],
        'heading_errors': [],
    }

    total_reward = 0.0
    t = 0.0

    for step in range(max_steps):
        # Get action
        if agent is not None:
            action, _ = agent.predict(obs, deterministic=True)
        elif controller is not None:
            action = controller.compute(env)
        else:
            action = np.zeros(env.action_space.shape[0])

        action = np.clip(action, env.action_space.low, env.action_space.high)

        # Record state before step
        data['positions'].append(env.vehicle.position.copy())
        data['attitudes'].append(env.vehicle.attitude.copy())
        data['velocities'].append(env.vehicle.relative_velocity.copy())
        data['actions'].append(action.copy())
        data['times'].append(t)

        # Get path following info if available
        task_info = info.get('task', {})
        if 'cross_track_error' in task_info:
            data['cross_track_errors'].append(task_info['cross_track_error'])
        if 'heading_error' in task_info:
            data['heading_errors'].append(task_info['heading_error'])

        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        data['rewards'].append(reward)
        t += env.config.get('time_step', 0.1)

        if terminated or truncated:
            break

    # Convert to arrays
    for key in data:
        data[key] = np.array(data[key])

    data['total_reward'] = total_reward
    data['success'] = info.get('task', {}).get('success', False)

    return data


def compare_trajectories(
    trajectories: Dict[str, Dict],
    reference_path: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare trajectories from different methods.

    Args:
        trajectories: Dictionary mapping method names to trajectory data
        reference_path: Reference path to follow
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig)

    colors = plt.cm.tab10.colors
    method_colors = {name: colors[i % len(colors)]
                     for i, name in enumerate(trajectories.keys())}

    # 3D trajectory plot
    ax1 = fig.add_subplot(gs[0, 0], projection='3d')

    if reference_path is not None:
        ax1.plot(reference_path[:, 0], reference_path[:, 1], -reference_path[:, 2],
                'k--', linewidth=2, label='Reference', alpha=0.7)

    for name, traj in trajectories.items():
        pos = traj['positions']
        ax1.plot(pos[:, 0], pos[:, 1], -pos[:, 2],
                color=method_colors[name], linewidth=2, label=name)
        # Mark start and end
        ax1.scatter([pos[0, 0]], [pos[0, 1]], [-pos[0, 2]],
                   marker='o', s=100, c=[method_colors[name]], edgecolors='black')
        ax1.scatter([pos[-1, 0]], [pos[-1, 1]], [-pos[-1, 2]],
                   marker='*', s=150, c=[method_colors[name]], edgecolors='black')

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Depth (m)')
    ax1.set_title('3D Trajectory Comparison')
    ax1.legend()

    # XY plane (top view)
    ax2 = fig.add_subplot(gs[0, 1])

    if reference_path is not None:
        ax2.plot(reference_path[:, 0], reference_path[:, 1],
                'k--', linewidth=2, label='Reference', alpha=0.7)

    for name, traj in trajectories.items():
        pos = traj['positions']
        ax2.plot(pos[:, 0], pos[:, 1], color=method_colors[name], linewidth=2, label=name)
        ax2.scatter([pos[0, 0]], [pos[0, 1]], marker='o', s=100,
                   c=[method_colors[name]], edgecolors='black')
        ax2.scatter([pos[-1, 0]], [pos[-1, 1]], marker='*', s=150,
                   c=[method_colors[name]], edgecolors='black')

    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Top View (XY Plane)')
    ax2.legend()
    ax2.axis('equal')

    # Depth over time
    ax3 = fig.add_subplot(gs[1, 0])

    for name, traj in trajectories.items():
        ax3.plot(traj['times'], -traj['positions'][:, 2],
                color=method_colors[name], linewidth=2, label=name)

    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Depth (m)')
    ax3.set_title('Depth Profile')
    ax3.legend()

    # Cross-track error over time
    ax4 = fig.add_subplot(gs[1, 1])

    for name, traj in trajectories.items():
        if len(traj['cross_track_errors']) > 0:
            times = traj['times'][:len(traj['cross_track_errors'])]
            ax4.plot(times, traj['cross_track_errors'],
                    color=method_colors[name], linewidth=2, label=name)

    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Cross-track Error (m)')
    ax4.set_title('Cross-track Error')
    ax4.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def compare_control_inputs(
    trajectories: Dict[str, Dict],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare control inputs from different methods.

    Args:
        trajectories: Dictionary mapping method names to trajectory data
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    n_actions = trajectories[list(trajectories.keys())[0]]['actions'].shape[1]

    fig, axes = plt.subplots(n_actions, 1, figsize=(12, 3 * n_actions), sharex=True)
    if n_actions == 1:
        axes = [axes]

    colors = plt.cm.tab10.colors
    action_names = ['Surge Thrust', 'Sway Thrust', 'Heave Thrust',
                    'Roll Torque', 'Pitch Torque', 'Yaw Torque'][:n_actions]

    for name, traj in trajectories.items():
        color = colors[list(trajectories.keys()).index(name) % len(colors)]
        actions = traj['actions']
        times = traj['times'][:len(actions)]

        for i, ax in enumerate(axes):
            ax.plot(times, actions[:, i], color=color, linewidth=1.5,
                   label=name, alpha=0.8)
            ax.set_ylabel(action_names[i] if i < len(action_names) else f'Action {i}')
            if i == 0:
                ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    axes[0].set_title('Control Input Comparison')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def compare_tracking_errors(
    trajectories: Dict[str, Dict],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare tracking errors from different methods.

    Args:
        trajectories: Dictionary mapping method names to trajectory data
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    colors = plt.cm.tab10.colors
    method_colors = {name: colors[i % len(colors)]
                     for i, name in enumerate(trajectories.keys())}

    # Cross-track error
    ax1 = axes[0, 0]
    for name, traj in trajectories.items():
        if len(traj['cross_track_errors']) > 0:
            times = traj['times'][:len(traj['cross_track_errors'])]
            ax1.plot(times, traj['cross_track_errors'],
                    color=method_colors[name], linewidth=2, label=name)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Cross-track Error (m)')
    ax1.set_title('Cross-track Error')
    ax1.legend()

    # Heading error
    ax2 = axes[0, 1]
    for name, traj in trajectories.items():
        if len(traj['heading_errors']) > 0:
            times = traj['times'][:len(traj['heading_errors'])]
            heading_errors_deg = np.degrees(traj['heading_errors'])
            ax2.plot(times, heading_errors_deg,
                    color=method_colors[name], linewidth=2, label=name)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Heading Error (deg)')
    ax2.set_title('Heading Error')
    ax2.legend()

    # Velocity magnitude
    ax3 = axes[1, 0]
    for name, traj in trajectories.items():
        velocities = traj['velocities']
        speed = np.linalg.norm(velocities[:, :3], axis=1)
        times = traj['times'][:len(speed)]
        ax3.plot(times, speed, color=method_colors[name], linewidth=2, label=name)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Speed (m/s)')
    ax3.set_title('Vehicle Speed')
    ax3.legend()

    # Cumulative reward
    ax4 = axes[1, 1]
    for name, traj in trajectories.items():
        rewards = traj['rewards']
        cumulative_reward = np.cumsum(rewards)
        times = traj['times'][:len(cumulative_reward)]
        ax4.plot(times, cumulative_reward, color=method_colors[name], linewidth=2, label=name)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Cumulative Reward')
    ax4.set_title('Cumulative Reward')
    ax4.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def plot_attitude_comparison(
    trajectories: Dict[str, Dict],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Compare attitude profiles from different methods.

    Args:
        trajectories: Dictionary mapping method names to trajectory data
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    colors = plt.cm.tab10.colors
    attitude_names = ['Roll', 'Pitch', 'Yaw']
    limits = [30, 45, None]  # degrees (constraints)

    for name, traj in trajectories.items():
        color = colors[list(trajectories.keys()).index(name) % len(colors)]
        attitudes_deg = np.degrees(traj['attitudes'])
        times = traj['times'][:len(attitudes_deg)]

        for i, ax in enumerate(axes):
            ax.plot(times, attitudes_deg[:, i], color=color, linewidth=2, label=name)
            ax.set_ylabel(f'{attitude_names[i]} (deg)')

            # Add constraint lines
            if limits[i] is not None:
                ax.axhline(y=limits[i], color='red', linestyle='--', alpha=0.7)
                ax.axhline(y=-limits[i], color='red', linestyle='--', alpha=0.7)

            if i == 0:
                ax.legend(loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    axes[0].set_title('Attitude Comparison')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
        print(f"Figure saved to: {output_path}")

    return fig


def generate_comparison_report(
    trajectories: Dict[str, Dict],
    output_path: Optional[str] = None,
) -> str:
    """
    Generate text report comparing methods.

    Args:
        trajectories: Dictionary mapping method names to trajectory data
        output_path: Path to save report

    Returns:
        Report string
    """
    report = []
    report.append("=" * 60)
    report.append("Method Comparison Report")
    report.append("=" * 60)

    for name, traj in trajectories.items():
        report.append(f"\n{name}:")
        report.append("-" * 40)

        # Basic metrics
        report.append(f"  Total Reward:       {traj['total_reward']:.2f}")
        report.append(f"  Success:            {'Yes' if traj['success'] else 'No'}")
        report.append(f"  Episode Length:     {len(traj['times'])}")

        # Tracking errors
        if len(traj['cross_track_errors']) > 0:
            cte = traj['cross_track_errors']
            report.append(f"  Cross-track Error:  {np.mean(cte):.3f} +/- {np.std(cte):.3f} m")
            report.append(f"    Max:              {np.max(np.abs(cte)):.3f} m")

        if len(traj['heading_errors']) > 0:
            he = np.degrees(traj['heading_errors'])
            report.append(f"  Heading Error:      {np.mean(np.abs(he)):.2f} +/- {np.std(he):.2f} deg")
            report.append(f"    Max:              {np.max(np.abs(he)):.2f} deg")

        # Velocity
        velocities = traj['velocities']
        speed = np.linalg.norm(velocities[:, :3], axis=1)
        report.append(f"  Mean Speed:         {np.mean(speed):.2f} m/s")
        report.append(f"  Max Speed:          {np.max(speed):.2f} m/s")

        # Control effort
        actions = traj['actions']
        control_effort = np.mean(np.sum(actions**2, axis=1))
        report.append(f"  Control Effort:     {control_effort:.4f}")

        # Attitude constraints
        attitudes_deg = np.degrees(traj['attitudes'])
        roll_violations = np.sum(np.abs(attitudes_deg[:, 0]) > 30)
        pitch_violations = np.sum(np.abs(attitudes_deg[:, 1]) > 45)
        report.append(f"  Roll Violations:    {roll_violations} steps")
        report.append(f"  Pitch Violations:   {pitch_violations} steps")

    report_str = "\n".join(report)

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report_str)
        print(f"Report saved to: {output_path}")

    print(report_str)
    return report_str


def main():
    parser = argparse.ArgumentParser(description='Compare Safe RL methods')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file'
    )
    parser.add_argument(
        '--baseline',
        type=str,
        choices=['pid', 'mpc', 'random'],
        default=None,
        help='Baseline controller to compare'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for figures'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed for evaluation'
    )
    parser.add_argument(
        '--max_steps',
        type=int,
        default=500,
        help='Maximum steps per episode'
    )

    args = parser.parse_args()

    import yaml
    import torch
    from experiments.safe_rl.algorithms import PPOLagrangian
    from experiments.safe_rl.train import load_config

    # Load model
    model_path = Path(args.model)
    results_dir = model_path.parent

    if args.config:
        config = load_config(args.config)
    else:
        config = load_config(str(results_dir / "config.yaml"))

    # Create environment
    env_config = config.get('env', {})
    task = env_config.get('task', 'path_following')
    env = AUVEnv(task=task)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # Create and load agent
    algo_config = config.get('algorithm', {})
    cost_config = config.get('cost', {})
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = PPOLagrangian(
        observation_dim=obs_dim,
        action_dim=act_dim,
        cost_limit=cost_config.get('cost_limit', 25.0),
        hidden_dims=algo_config.get('hidden_dims', [256, 256]),
        activation=algo_config.get('activation', 'tanh'),
        device=device,
    )
    agent.load(str(model_path))

    # Collect trajectories
    trajectories = {}

    print("Collecting Safe RL trajectory...")
    trajectories['Safe RL (Ours)'] = collect_trajectory(
        env, agent=agent, max_steps=args.max_steps, seed=args.seed
    )

    # Add baseline if specified
    if args.baseline:
        print(f"Collecting {args.baseline.upper()} trajectory...")

        if args.baseline == 'random':
            class RandomController:
                def __init__(self, action_space):
                    self.action_space = action_space
                def compute(self, env):
                    return self.action_space.sample()

            controller = RandomController(env.action_space)
            trajectories['Random'] = collect_trajectory(
                env, controller=controller, max_steps=args.max_steps, seed=args.seed
            )

        elif args.baseline == 'pid':
            # Try to load PID controller
            try:
                sys.path.insert(0, str(project_root / "baselines" / "classical" / "path_following"))
                from pid import PathFollowingPID
                controller = PathFollowingPID()
                trajectories['PID'] = collect_trajectory(
                    env, controller=controller, max_steps=args.max_steps, seed=args.seed
                )
            except ImportError:
                print("Warning: PID controller not found")

    # Create output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = results_dir / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    print("\nGenerating comparison plots...")

    compare_trajectories(
        trajectories,
        output_path=str(output_dir / "trajectory_comparison.png"),
    )

    compare_control_inputs(
        trajectories,
        output_path=str(output_dir / "control_comparison.png"),
    )

    compare_tracking_errors(
        trajectories,
        output_path=str(output_dir / "error_comparison.png"),
    )

    plot_attitude_comparison(
        trajectories,
        output_path=str(output_dir / "attitude_comparison.png"),
    )

    generate_comparison_report(
        trajectories,
        output_path=str(output_dir / "comparison_report.txt"),
    )

    print(f"\nComparison results saved to: {output_dir}")

    env.close()
    plt.show()


if __name__ == '__main__':
    main()

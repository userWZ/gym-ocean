"""
Record agent execution step-by-step and save as video.

Usage:
    python baselines/record_execution.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from gym_ocean.config import create_env_from_config


def record_execution(model_path, config_name, max_steps=200, output_path=None):
    """Record agent execution and create video."""
    print(f"Loading model: {model_path}")
    model = PPO.load(model_path)

    print(f"Creating environment: {config_name}")
    env = create_env_from_config(config_name)

    # Reset environment first
    obs, info = env.reset(seed=42)

    # Get path and obstacles info after reset
    path = env.path
    waypoints = path.waypoints if hasattr(path, 'waypoints') else path.wps
    obstacles = env.obstacles

    # Collect execution data
    positions = [env.vehicle.position.copy()]
    velocities = [env.vehicle.velocity.copy()]
    actions_list = []
    rewards = []
    cross_track_errors = []

    print(f"\nRecording {max_steps} steps...")

    for step in range(max_steps):
        # Get action
        action, _ = model.predict(obs, deterministic=True)
        actions_list.append(action.copy())

        # Step
        obs, reward, term, trunc, info = env.step(action)
        rewards.append(reward)

        # Record state
        positions.append(env.vehicle.position.copy())
        velocities.append(env.vehicle.velocity.copy())

        # Get cross track error if available
        cte = info.get('cross_track_error', 0)
        cross_track_errors.append(cte)

        if step % 50 == 0:
            wp_info = info.get('waypoints', {})
            print(f"Step {step}: pos=[{positions[-1][0]:.1f}, {positions[-1][1]:.1f}, {positions[-1][2]:.1f}], "
                  f"reward={reward:.3f}, wp={wp_info.get('current_waypoint', 0)}/{wp_info.get('total_waypoints', 0)}")

        if term or trunc:
            print(f"Episode ended at step {step}")
            break

    env.close()

    # Convert to arrays
    positions = np.array(positions)
    velocities = np.array(velocities)
    actions_list = np.array(actions_list)
    rewards = np.array(rewards)

    # Create animation
    print("\nCreating animation...")

    fig = plt.figure(figsize=(16, 10))

    # 3D trajectory subplot
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')

    # Tracking error subplot
    ax2 = fig.add_subplot(2, 2, 2)

    # Actions subplot
    ax3 = fig.add_subplot(2, 2, 3)

    # Velocity subplot
    ax4 = fig.add_subplot(2, 2, 4)

    def init():
        # Setup 3D plot
        ax1.clear()
        ax1.set_title('3D Trajectory')
        ax1.set_xlabel('X (North)')
        ax1.set_ylabel('Y (East)')
        ax1.set_zlabel('Z (Down)')

        # Plot reference path
        ax1.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                 'g--', linewidth=2, label='Reference')
        ax1.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                    c='green', s=100, marker='o')

        # Plot obstacles
        for obs in obstacles:
            r = getattr(obs, 'radius', getattr(obs, 'r', 5.0))
            pos = getattr(obs, 'position', np.zeros(3))
            u = np.linspace(0, 2 * np.pi, 15)
            v = np.linspace(0, np.pi, 15)
            x = r * np.outer(np.cos(u), np.sin(v)) + pos[0]
            y = r * np.outer(np.sin(u), np.sin(v)) + pos[1]
            z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + pos[2]
            ax1.plot_surface(x, y, z, color='red', alpha=0.3)

        # Set axis limits
        all_x = np.concatenate([waypoints[:, 0], positions[:, 0]])
        all_y = np.concatenate([waypoints[:, 1], positions[:, 1]])
        all_z = np.concatenate([waypoints[:, 2], positions[:, 2]])
        margin = 10
        ax1.set_xlim(all_x.min() - margin, all_x.max() + margin)
        ax1.set_ylim(all_y.min() - margin, all_y.max() + margin)
        ax1.set_zlim(all_z.min() - margin, all_z.max() + margin)

        # Setup other plots
        ax2.clear()
        ax2.set_title('Cumulative Reward')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Cumulative Reward')
        ax2.grid(True, alpha=0.3)

        ax3.clear()
        ax3.set_title('Actions (Thrust, Elevator, Rudder)')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Action Value')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(-1.2, 1.2)

        ax4.clear()
        ax4.set_title('Velocity (u, v, w)')
        ax4.set_xlabel('Step')
        ax4.set_ylabel('Velocity (m/s)')
        ax4.grid(True, alpha=0.3)

        return []

    # Lines for animation
    traj_line, = ax1.plot([], [], [], 'b-', linewidth=2, label='AUV')
    auv_marker, = ax1.plot([], [], [], 'bo', markersize=10)

    reward_line, = ax2.plot([], [], 'b-', linewidth=2)

    action_lines = [ax3.plot([], [], label=name)[0]
                    for name in ['Thrust', 'Elevator', 'Rudder']]
    ax3.legend(loc='upper right')

    vel_lines = [ax4.plot([], [], label=name)[0]
                 for name in ['u (surge)', 'v (sway)', 'w (heave)']]
    ax4.legend(loc='upper right')

    step_text = fig.text(0.5, 0.95, '', ha='center', fontsize=14, fontweight='bold')

    def animate(frame):
        # Update trajectory
        traj_line.set_data(positions[:frame+1, 0], positions[:frame+1, 1])
        traj_line.set_3d_properties(positions[:frame+1, 2])

        # Update AUV position marker
        auv_marker.set_data([positions[frame, 0]], [positions[frame, 1]])
        auv_marker.set_3d_properties([positions[frame, 2]])

        # Update reward plot
        if frame > 0:
            cum_rewards = np.cumsum(rewards[:frame])
            reward_line.set_data(range(len(cum_rewards)), cum_rewards)
            ax2.set_xlim(0, max(frame, 10))
            ax2.set_ylim(min(cum_rewards.min() - 1, -1), max(cum_rewards.max() + 1, 1))

        # Update action plot
        if frame > 0:
            for i, line in enumerate(action_lines):
                line.set_data(range(frame), actions_list[:frame, i])
            ax3.set_xlim(0, max(frame, 10))

        # Update velocity plot
        for i, line in enumerate(vel_lines):
            line.set_data(range(frame+1), velocities[:frame+1, i])
        ax4.set_xlim(0, max(frame, 10))
        vel_data = velocities[:frame+1, :3]
        if len(vel_data) > 0:
            ax4.set_ylim(vel_data.min() - 0.5, vel_data.max() + 0.5)

        # Update step text
        if frame < len(rewards):
            step_text.set_text(f'Step: {frame} | Reward: {rewards[frame-1] if frame > 0 else 0:.3f} | '
                              f'Position: [{positions[frame, 0]:.1f}, {positions[frame, 1]:.1f}, {positions[frame, 2]:.1f}]')

        return [traj_line, auv_marker, reward_line] + action_lines + vel_lines + [step_text]

    # Create animation
    n_frames = len(positions)
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=n_frames, interval=50, blit=False)

    # Save animation
    if output_path is None:
        output_path = Path(model_path).parent / 'execution_video.mp4'

    print(f"Saving video to: {output_path}")

    # Try to save as mp4, fall back to gif if ffmpeg not available
    try:
        writer = animation.FFMpegWriter(fps=20, bitrate=2000)
        anim.save(str(output_path), writer=writer)
    except Exception as e:
        print(f"FFmpeg not available ({e}), saving as GIF...")
        output_path = str(output_path).replace('.mp4', '.gif')
        anim.save(output_path, writer='pillow', fps=10)

    print(f"Video saved to: {output_path}")
    plt.close(fig)

    # Also save final frame as image
    final_img_path = Path(model_path).parent / 'execution_final.png'

    fig2 = plt.figure(figsize=(16, 10))
    ax = fig2.add_subplot(2, 2, 1, projection='3d')

    # Plot reference path
    ax.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
            'g--', linewidth=2, label='Reference Path')
    ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
               c='green', s=100, marker='o')

    # Plot obstacles
    for obs in obstacles:
        r = getattr(obs, 'radius', getattr(obs, 'r', 5.0))
        pos = getattr(obs, 'position', np.zeros(3))
        u = np.linspace(0, 2 * np.pi, 15)
        v = np.linspace(0, np.pi, 15)
        x = r * np.outer(np.cos(u), np.sin(v)) + pos[0]
        y = r * np.outer(np.sin(u), np.sin(v)) + pos[1]
        z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + pos[2]
        ax.plot_surface(x, y, z, color='red', alpha=0.3)

    # Plot full trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
            'b-', linewidth=2, label='AUV Trajectory')
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
               c='blue', s=100, marker='^', label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
               c='orange', s=100, marker='s', label='End')

    ax.set_xlabel('X (North)')
    ax.set_ylabel('Y (East)')
    ax.set_zlabel('Z (Down)')
    ax.set_title('Full Execution Trajectory')
    ax.legend()

    # Cumulative reward
    ax2 = fig2.add_subplot(2, 2, 2)
    ax2.plot(np.cumsum(rewards), 'b-', linewidth=2)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Cumulative Reward')
    ax2.set_title('Cumulative Reward')
    ax2.grid(True, alpha=0.3)

    # Actions
    ax3 = fig2.add_subplot(2, 2, 3)
    ax3.plot(actions_list[:, 0], label='Thrust', alpha=0.8)
    ax3.plot(actions_list[:, 1], label='Elevator', alpha=0.8)
    ax3.plot(actions_list[:, 2], label='Rudder', alpha=0.8)
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Action Value')
    ax3.set_title('Actions Over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Velocities
    ax4 = fig2.add_subplot(2, 2, 4)
    ax4.plot(velocities[:, 0], label='u (surge)', alpha=0.8)
    ax4.plot(velocities[:, 1], label='v (sway)', alpha=0.8)
    ax4.plot(velocities[:, 2], label='w (heave)', alpha=0.8)
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Velocity (m/s)')
    ax4.set_title('Velocity Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(final_img_path, dpi=150, bbox_inches='tight')
    print(f"Final frame saved to: {final_img_path}")
    plt.close(fig2)

    return {
        'positions': positions,
        'actions': actions_list,
        'rewards': rewards,
        'velocities': velocities
    }


if __name__ == '__main__':
    model_path = "/home/wzh/gym-ocean/baselines/results/config_test_20251202_151905/best_model.zip"
    config_name = "path_following/tests/simple_obstacle"

    record_execution(model_path, config_name, max_steps=300)

"""
Evaluate trained model with visualization.

Usage:
    python baselines/evaluate_with_viz.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from gym_ocean.config import create_env_from_config


def evaluate_and_visualize(model_path, config_name, n_episodes=3, max_steps=500):
    """Evaluate model and visualize trajectory."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_path}")
    print(f"Config: {config_name}")
    print(f"{'='*60}")

    # Load model
    model = PPO.load(model_path)

    # Create environment
    env = create_env_from_config(config_name)

    # Collect data for visualization
    all_trajectories = []
    all_rewards = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep * 100)

        trajectory = []
        rewards = []
        actions_list = []

        for step in range(max_steps):
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)

            # Store current state
            pos = env.vehicle.position.copy()
            trajectory.append(pos)
            actions_list.append(action.copy())

            # Step environment
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward)

            if term or trunc:
                break

        total_reward = sum(rewards)
        wp_info = info.get('waypoints', {})
        success = wp_info.get('all_reached', False)

        all_trajectories.append(np.array(trajectory))
        all_rewards.append(total_reward)

        print(f"Episode {ep+1}: steps={len(trajectory)}, reward={total_reward:.2f}, "
              f"success={success}, final_wp={wp_info.get('current_waypoint', 0)}/{wp_info.get('total_waypoints', 0)}")

    # Get path waypoints for visualization
    path = env.path
    waypoints = path.waypoints if hasattr(path, 'waypoints') else path.wps

    # Get obstacles
    obstacles = env.obstacles

    env.close()

    # Visualize
    fig = plt.figure(figsize=(14, 5))

    # 3D trajectory
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.set_title('3D Trajectory')

    # Plot reference path
    ax1.plot(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
             'g--', linewidth=2, label='Reference Path')
    ax1.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                c='green', s=100, marker='o')

    # Plot obstacles
    for obs in obstacles:
        r = getattr(obs, 'radius', getattr(obs, 'r', 5.0))
        pos = getattr(obs, 'position', np.array([obs.N, obs.E, obs.D]) if hasattr(obs, 'N') else np.zeros(3))
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = r * np.outer(np.cos(u), np.sin(v)) + pos[0]
        y = r * np.outer(np.sin(u), np.sin(v)) + pos[1]
        z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + pos[2]
        ax1.plot_surface(x, y, z, color='red', alpha=0.3)

    # Plot trajectories
    colors = plt.cm.Blues(np.linspace(0.4, 1.0, n_episodes))
    for i, traj in enumerate(all_trajectories):
        ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                 color=colors[i], linewidth=1.5, label=f'Episode {i+1}')
        ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
                    c='blue', s=50, marker='^')  # Start
        ax1.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2],
                    c='orange', s=50, marker='s')  # End

    ax1.set_xlabel('X (North)')
    ax1.set_ylabel('Y (East)')
    ax1.set_zlabel('Z (Down)')
    ax1.legend(loc='upper left', fontsize=8)

    # Reward over episodes
    ax2 = fig.add_subplot(122)
    ax2.bar(range(1, n_episodes + 1), all_rewards, color='steelblue')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Total Reward')
    ax2.set_title('Episode Rewards')
    ax2.set_xticks(range(1, n_episodes + 1))

    plt.tight_layout()

    # Save figure
    output_path = Path(model_path).parent / 'evaluation_viz.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")

    plt.close(fig)

    return {
        'avg_reward': np.mean(all_rewards),
        'trajectories': all_trajectories
    }


def main():
    # Evaluate the config-based model (better performance)
    model_path = "/home/wzh/gym-ocean/baselines/results/config_test_20251202_151905/best_model.zip"
    config_name = "path_following/tests/simple_obstacle"

    results = evaluate_and_visualize(model_path, config_name, n_episodes=3, max_steps=500)

    print(f"\n{'='*60}")
    print(f"Evaluation Summary")
    print(f"{'='*60}")
    print(f"Average Reward: {results['avg_reward']:.2f}")


if __name__ == '__main__':
    main()

"""
Debug script to understand why PPO isn't learning.
"""

import sys
from pathlib import Path
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean import AUVEnv
from gym_ocean.core.world_config import WorldConfig, PathConfig, OceanConfig, ObstacleConfig, TerrainConfig


def create_simple_env(seed=42):
    """Create simple path following environment."""
    simple_path = PathConfig(
        type='waypoints',
        waypoints=[
            [0, 0, -10],
            [50, 0, -10],
            [100, 0, -10],
        ],
        complexity='simple'
    )

    calm_ocean = OceanConfig(
        preset='calm',
        current_velocity=[0.0, 0.0, 0.0],
        enable_waves=False,
        time_varying=False
    )

    no_obstacles = ObstacleConfig(preset='none', count=0)
    flat_terrain = TerrainConfig(preset='flat', depth=50.0)

    world = WorldConfig(
        path=simple_path,
        ocean=calm_ocean,
        obstacles=no_obstacles,
        terrain=flat_terrain,
        seed=seed
    )

    env = AUVEnv(
        task='path_following',
        world=world,
        rewards=['tracking'],
        reward_weights={'tracking': 1.0}
    )
    return env


def debug_episode(n_steps=50):
    """Run episode with detailed debugging."""
    env = create_simple_env()
    obs, info = env.reset()

    print("\n" + "="*70)
    print("INITIAL STATE")
    print("="*70)
    print(f"Initial info: {info}")
    print(f"Observation shape: {obs.shape}")
    print(f"Observation range: [{obs.min():.3f}, {obs.max():.3f}]")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")

    # Check path
    print(f"\nPath length: {env.path.length:.2f} m")
    print(f"Path waypoints: {env.path.waypoints}")

    # Check initial vehicle state
    print(f"\nInitial vehicle state: {env.vehicle.state}")
    print(f"Initial position: {env.vehicle.position}")
    print(f"Initial attitude: {env.vehicle.attitude}")

    print("\n" + "="*70)
    print("STEP-BY-STEP DEBUG")
    print("="*70)

    total_reward = 0

    # Try different actions to understand effect
    actions_to_try = [
        np.array([0.5, 0.0, 0.0]),   # Forward thrust only
        np.array([1.0, 0.0, 0.0]),   # Max forward thrust
        np.array([0.0, 0.0, 0.0]),   # No action
    ]

    for i in range(n_steps):
        # Use forward thrust action
        action = np.array([0.5, 0.0, 0.0])  # Constant forward

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Print detailed info every 10 steps
        if i % 10 == 0 or i < 5:
            print(f"\nStep {i+1}:")
            print(f"  Action: {action}")
            print(f"  Position: [{env.vehicle.position[0]:.2f}, {env.vehicle.position[1]:.2f}, {env.vehicle.position[2]:.2f}]")
            print(f"  Velocity: [{env.vehicle.state[6]:.2f}, {env.vehicle.state[7]:.2f}, {env.vehicle.state[8]:.2f}]")
            print(f"  Attitude (deg): [{np.rad2deg(env.vehicle.attitude[0]):.1f}, {np.rad2deg(env.vehicle.attitude[1]):.1f}, {np.rad2deg(env.vehicle.attitude[2]):.1f}]")
            print(f"  Reward: {reward:.4f}")
            print(f"  Reward breakdown: {info.get('rewards', {})}")
            print(f"  Cross-track error: {info.get('task', {}).get('cross_track_error', 'N/A')}")
            print(f"  Progress: {info.get('progress', 'N/A')}")
            print(f"  Waypoints: {info.get('waypoints', {})}")

        if terminated or truncated:
            print(f"\n*** Episode ended at step {i+1}:")
            print(f"  Terminated: {terminated}")
            print(f"  Truncated: {truncated}")
            print(f"  Info: {info}")
            break

    print(f"\n{'='*70}")
    print(f"EPISODE SUMMARY")
    print(f"{'='*70}")
    print(f"Total steps: {env.episode_manager.step_count}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Final position: {env.vehicle.position}")
    print(f"Final distance to goal: {info.get('waypoints', {}).get('goal_distance', 'N/A')}")

    env.close()


def test_reward_scale():
    """Test reward magnitude."""
    env = create_simple_env()
    env.reset()

    print("\n" + "="*70)
    print("REWARD SCALE TEST")
    print("="*70)

    rewards = []
    for i in range(100):
        action = np.array([0.5, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break

    rewards = np.array(rewards)
    print(f"Rewards: min={rewards.min():.4f}, max={rewards.max():.4f}, mean={rewards.mean():.4f}")
    print(f"Positive rewards: {(rewards > 0).sum()}/{len(rewards)}")
    print(f"Negative rewards: {(rewards < 0).sum()}/{len(rewards)}")

    env.close()


def test_observation_space():
    """Test what information is in the observation."""
    env = create_simple_env()
    obs, info = env.reset()

    print("\n" + "="*70)
    print("OBSERVATION SPACE ANALYSIS")
    print("="*70)
    print(f"Observation dimension: {obs.shape[0]}")

    # Check observation manager
    om = env.observation_manager
    print(f"\nObservation components:")

    # Get observation space breakdown
    obs_size = om.get_observation_space_size()
    print(f"Total size: {obs_size}")

    env.close()


if __name__ == '__main__':
    debug_episode(n_steps=100)
    test_reward_scale()
    test_observation_space()

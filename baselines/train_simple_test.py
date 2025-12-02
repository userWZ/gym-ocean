"""
Simple PPO training test for path following.

This script tests if the environment and PPO training work correctly
with the simplest possible setup:
- Straight line path (no complex trajectory)
- No obstacles
- No ocean current (calm)
- Short training (50k steps)

Usage:
    python baselines/train_simple_test.py
"""

import sys
from pathlib import Path
from datetime import datetime

import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed

from gym_ocean import AUVEnv
from gym_ocean.core.world_config import WorldConfig, PathConfig, OceanConfig, ObstacleConfig, TerrainConfig


def create_simple_env(seed=42):
    """Create the simplest possible path following environment."""

    # Simple straight path - QPMI needs at least 3 waypoints
    simple_path = PathConfig(
        type='waypoints',
        waypoints=[
            [0, 0, -10],      # Start
            [50, 0, -10],     # Middle
            [100, 0, -10],    # End (100m straight ahead)
        ],
        complexity='simple'
    )

    # No ocean current
    calm_ocean = OceanConfig(
        preset='calm',
        current_velocity=[0.0, 0.0, 0.0],  # Explicitly set to zero
        enable_waves=False,
        time_varying=False
    )

    # No obstacles
    no_obstacles = ObstacleConfig(
        preset='none',
        count=0
    )

    # Flat terrain
    flat_terrain = TerrainConfig(
        preset='flat',
        depth=50.0
    )

    # Create world config
    world = WorldConfig(
        path=simple_path,
        ocean=calm_ocean,
        obstacles=no_obstacles,
        terrain=flat_terrain,
        seed=seed
    )

    # Create environment
    env = AUVEnv(
        task='path_following',
        world=world,
        rewards=['tracking'],  # Only tracking reward
        reward_weights={'tracking': 1.0}
    )

    return env


def make_env(seed=42, rank=0):
    """Create wrapped environment for vectorization."""
    def _init():
        env = create_simple_env(seed + rank)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def run_random_agent_test(n_episodes=5):
    """Test environment with random actions first."""
    print("\n" + "=" * 60)
    print("Testing environment with random actions...")
    print("=" * 60)

    env = create_simple_env()

    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        step = 0

        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            if terminated or truncated:
                break

        waypoint_info = info.get('waypoints', {})
        collision_info = info.get('collision', {})

        print(f"Episode {ep+1}: Steps={step}, Reward={total_reward:.2f}, "
              f"Waypoints={waypoint_info.get('current_waypoint', 0)}/{waypoint_info.get('total_waypoints', 0)}, "
              f"Collision={collision_info.get('collided', False)}")

    env.close()
    print("\nRandom agent test completed.\n")


def train_ppo(total_timesteps=50000, n_envs=4, seed=42):
    """Train PPO on simple path following."""
    print("\n" + "=" * 60)
    print("Training PPO on simple path following task")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of envs: {n_envs}")
    print(f"Seed: {seed}")
    print("=" * 60)

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path(__file__).parent / 'results' / f'simple_test_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create environments
    train_env = DummyVecEnv([make_env(seed, i) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(seed + 1000, 0)])

    # Create model with simple config
    model = PPO(
        policy='MlpPolicy',
        env=train_env,
        learning_rate=3e-4,
        n_steps=1024,  # Smaller for faster updates
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=str(results_dir / 'logs'),
        seed=seed
    )

    print(f"\nModel architecture:")
    print(model.policy)
    print()

    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(results_dir),
        log_path=str(results_dir / 'logs'),
        eval_freq=max(5000 // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # Train
    print("\nStarting training...")
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=eval_callback,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted.")

    # Save final model
    model.save(str(results_dir / 'final_model'))
    print(f"\nModel saved to: {results_dir}")

    # Cleanup
    train_env.close()
    eval_env.close()

    return str(results_dir)


def evaluate_trained_model(model_path, n_episodes=10):
    """Evaluate the trained model."""
    print("\n" + "=" * 60)
    print("Evaluating trained model")
    print("=" * 60)

    model = PPO.load(model_path)
    env = create_simple_env(seed=999)

    total_rewards = []
    successes = []
    episode_lengths = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        step = 0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if terminated or truncated:
                break

        waypoint_info = info.get('waypoints', {})
        all_reached = waypoint_info.get('all_reached', False)
        collision = info.get('collision', {}).get('collided', False)
        success = all_reached and not collision

        total_rewards.append(total_reward)
        successes.append(success)
        episode_lengths.append(step)

        print(f"Episode {ep+1}: Reward={total_reward:.2f}, Steps={step}, "
              f"Success={success}, AllWaypoints={all_reached}, Collision={collision}")

    env.close()

    print("\n" + "-" * 40)
    print("Summary:")
    print(f"  Average Reward: {np.mean(total_rewards):.2f} +/- {np.std(total_rewards):.2f}")
    print(f"  Success Rate: {np.mean(successes)*100:.1f}%")
    print(f"  Average Episode Length: {np.mean(episode_lengths):.1f}")
    print("-" * 40)

    return {
        'avg_reward': np.mean(total_rewards),
        'success_rate': np.mean(successes),
        'avg_length': np.mean(episode_lengths)
    }


def main():
    """Main function."""
    print("\n" + "=" * 60)
    print("Simple PPO Path Following Test")
    print("=" * 60)
    print("\nThis test verifies that:")
    print("1. The environment runs correctly")
    print("2. PPO can learn something on the simplest task")
    print("3. The observation/action spaces are working")

    # Step 1: Test with random agent
    run_random_agent_test(n_episodes=3)

    # Step 2: Train PPO
    results_dir = train_ppo(total_timesteps=50000, n_envs=4, seed=42)

    # Step 3: Evaluate
    model_path = Path(results_dir) / 'final_model'
    results = evaluate_trained_model(str(model_path), n_episodes=10)

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

    if results['success_rate'] > 0.5:
        print("PASS: PPO learned to follow the path!")
    elif results['avg_reward'] > 0:
        print("PARTIAL: PPO improved but didn't achieve high success rate")
    else:
        print("FAIL: PPO did not learn effectively")

    return results


if __name__ == '__main__':
    main()

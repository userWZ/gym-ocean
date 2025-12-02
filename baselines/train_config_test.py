"""
Simple PPO training using config system.

Uses native AUVEnv without wrapper - tests the environment's built-in
observation and reward system.

Config: path_following/curriculum/simple_obstacle
- 4 waypoints curved trajectory
- 2 obstacles

Usage:
    python baselines/train_config_test.py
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

from gym_ocean.config import create_env_from_config


def create_env(seed=42):
    """Create environment from config."""
    env = create_env_from_config('path_following/tests/simple_obstacle')
    env.reset(seed=seed)
    return env


def make_env(seed=42, rank=0):
    """Create wrapped environment for vectorization."""
    def _init():
        env = create_env(seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def run_manual_test(n_steps=500):
    """Test with constant forward thrust."""
    print("\n" + "=" * 60)
    print("Manual test: constant forward thrust")
    print("=" * 60)

    env = create_env()
    obs, info = env.reset()

    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")

    total_reward = 0
    for i in range(n_steps):
        action = np.array([1.0, 0.0, 0.0])  # Full thrust forward
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward

        if i % 100 == 0:
            wp_info = info.get('waypoints', {})
            pos = env.vehicle.position
            print(f"Step {i}: pos=[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}], "
                  f"reward={reward:.3f}, total={total_reward:.2f}, "
                  f"wp={wp_info.get('current_waypoint', 0)}/{wp_info.get('total_waypoints', 0)}")

        if term or trunc:
            wp_info = info.get('waypoints', {})
            print(f"\nEpisode ended at step {i+1}")
            print(f"Terminated: {term}, Truncated: {trunc}")
            print(f"Total reward: {total_reward:.2f}")
            print(f"Goal reached: {wp_info.get('all_reached', False)}")
            break

    env.close()


def run_random_test(n_episodes=5):
    """Test with random actions."""
    print("\n" + "=" * 60)
    print("Random test")
    print("=" * 60)

    env = create_env()

    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        step = 0

        while step < 2000:
            action = env.action_space.sample()
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            step += 1

            if term or trunc:
                break

        wp_info = info.get('waypoints', {})
        print(f"Episode {ep+1}: steps={step}, reward={total_reward:.2f}, "
              f"waypoints={wp_info.get('current_waypoint', 0)}/{wp_info.get('total_waypoints', 0)}")

    env.close()


def train_ppo(total_timesteps=100000, n_envs=4, seed=42):
    """Train PPO using config-based environment."""
    print("\n" + "=" * 60)
    print("Training PPO (config-based, no wrapper)")
    print("=" * 60)
    print(f"Config: path_following/tests/simple_obstacle")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of envs: {n_envs}")
    print("=" * 60)

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path(__file__).parent / 'results' / f'config_test_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create environments
    train_env = DummyVecEnv([make_env(seed, i) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(seed + 1000, 0)])

    # Create model
    model = PPO(
        policy='MlpPolicy',
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=str(results_dir / 'logs'),
        seed=seed,
        device='auto'
    )

    print(f"\nModel architecture:")
    print(model.policy)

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


def evaluate_model(model_path, n_episodes=10):
    """Evaluate the trained model."""
    print("\n" + "=" * 60)
    print("Evaluating trained model")
    print("=" * 60)

    model = PPO.load(model_path)
    env = create_env(seed=999)

    results = []
    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        step = 0

        while step < 2000:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            step += 1

            if term or trunc:
                break

        wp_info = info.get('waypoints', {})
        success = wp_info.get('all_reached', False)
        results.append({
            'reward': total_reward,
            'steps': step,
            'success': success,
        })

        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={step}, success={success}")

    env.close()

    # Summary
    avg_reward = np.mean([r['reward'] for r in results])
    success_rate = np.mean([r['success'] for r in results])
    avg_steps = np.mean([r['steps'] for r in results])

    print("\n" + "-" * 40)
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Success Rate: {success_rate*100:.1f}%")
    print(f"Average Steps: {avg_steps:.1f}")
    print("-" * 40)

    return {'avg_reward': avg_reward, 'success_rate': success_rate}


def main():
    print("\n" + "=" * 60)
    print("PPO Training with Config System")
    print("=" * 60)
    print("\nFeatures:")
    print("- Uses YAML config: path_following/tests/simple_obstacle")
    print("- Native AUVEnv observation (242D)")
    print("- Native reward: tracking + obstacle_avoidance")
    print("- 4 waypoints curved path + 2 obstacles")

    # Step 1: Test environment
    run_manual_test(n_steps=500)
    run_random_test(n_episodes=3)

    # Step 2: Train PPO
    results_dir = train_ppo(total_timesteps=100000, n_envs=4, seed=42)

    # Step 3: Evaluate
    model_path = Path(results_dir) / 'final_model'
    results = evaluate_model(str(model_path), n_episodes=10)

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

    if results['success_rate'] > 0.5:
        print("SUCCESS: PPO learned to follow the path!")
    elif results['avg_reward'] > 0:
        print("PARTIAL: PPO improved but didn't achieve high success rate")
    else:
        print("NEEDS TUNING: Consider adjusting rewards or observation")


if __name__ == '__main__':
    main()

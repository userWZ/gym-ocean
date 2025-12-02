"""
Simple PPO training test v2 - with improved reward design.

Fixes from v1:
- Uses distance-based reward instead of progress-delta
- Adds continuous tracking reward
- Reduces observation space

Usage:
    python baselines/train_simple_test_v2.py
"""

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import gymnasium as gym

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


class SimplifiedAUVWrapper(gym.Wrapper):
    """
    Wrapper that simplifies observation and improves reward.

    Observation (14D):
    - AUV velocity [u, v, w] (3D)
    - AUV attitude [roll, pitch, yaw] (3D)
    - AUV angular velocity [p, q, r] (3D)
    - Path tracking errors [cross_track, heading, pitch] (3D)
    - Distance to goal (1D)
    - Forward speed error (1D)

    Reward:
    - Dense reward based on tracking errors
    - Progress bonus
    - Goal reaching bonus
    """

    def __init__(self, env):
        super().__init__(env)
        # Simplified observation space (14D instead of 242D)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(14,), dtype=np.float32
        )
        self.max_steps = env.config.get('max_steps', 2000)
        self.previous_distance_to_goal = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_distance_to_goal = None
        simplified_obs = self._get_simplified_obs()
        return simplified_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Get simplified observation
        simplified_obs = self._get_simplified_obs()

        # Compute improved reward
        improved_reward = self._compute_improved_reward(info)

        return simplified_obs, improved_reward, terminated, truncated, info

    def _get_simplified_obs(self):
        """Build simplified observation vector."""
        obs = np.zeros(14, dtype=np.float32)
        env = self.env

        # Velocity (normalized)
        obs[0] = np.clip(env.vehicle.relative_velocity[0] / 2.5, -1, 1)  # u
        obs[1] = np.clip(env.vehicle.relative_velocity[1] / 0.5, -1, 1)  # v
        obs[2] = np.clip(env.vehicle.relative_velocity[2] / 0.5, -1, 1)  # w

        # Attitude (normalized by pi)
        obs[3] = np.clip(env.vehicle.roll / np.pi, -1, 1)
        obs[4] = np.clip(env.vehicle.pitch / np.pi, -1, 1)
        obs[5] = np.clip(env.vehicle.yaw / np.pi, -1, 1)

        # Angular velocity (normalized)
        obs[6] = np.clip(env.vehicle.angular_velocity[0] / 1.0, -1, 1)  # p
        obs[7] = np.clip(env.vehicle.angular_velocity[1] / 0.5, -1, 1)  # q
        obs[8] = np.clip(env.vehicle.angular_velocity[2] / 0.5, -1, 1)  # r

        # Path tracking errors (from path_follower)
        obs[9] = np.clip(env.path_follower.cross_track_error / 20.0, -1, 1)
        obs[10] = np.clip(env.path_follower.heading_error / np.pi, -1, 1)
        obs[11] = np.clip(env.path_follower.pitch_error / np.pi, -1, 1)

        # Distance to current goal waypoint
        if env.waypoint_manager is not None:
            goal_dist = env.waypoint_manager.get_distance_to_goal(env.vehicle.position)
            obs[12] = np.clip(goal_dist / 100.0, 0, 1)
        else:
            obs[12] = 1.0

        # Speed error (cruise speed control)
        target_speed = 1.5
        speed_error = (target_speed - env.vehicle.relative_velocity[0]) / target_speed
        obs[13] = np.clip(speed_error, -1, 1)

        return obs

    def _compute_improved_reward(self, info):
        """Compute dense reward based on tracking performance."""
        env = self.env
        reward = 0.0

        # 1. Cross-track error penalty (continuous)
        cte = abs(env.path_follower.cross_track_error)
        reward -= 0.1 * min(cte / 20.0, 1.0)  # Max penalty -0.1 per step

        # 2. Heading error penalty (continuous)
        he = abs(env.path_follower.heading_error)
        reward -= 0.05 * min(he / np.pi, 1.0)  # Max penalty -0.05 per step

        # 3. Forward velocity reward (encourage moving forward)
        u = env.vehicle.relative_velocity[0]
        if u > 0:
            reward += 0.05 * min(u / 2.5, 1.0)  # Max bonus +0.05 per step

        # 4. Distance-based progress reward
        wp_info = info.get('waypoints', {})
        current_dist = wp_info.get('goal_distance', 100.0)
        if self.previous_distance_to_goal is not None:
            progress = self.previous_distance_to_goal - current_dist
            if progress > 0:
                reward += 0.2 * min(progress / 5.0, 1.0)  # Reward for getting closer
        self.previous_distance_to_goal = current_dist

        # 5. Waypoint bonus
        if wp_info.get('waypoints_passed', 0) > 0:
            # Already counted in the main reward
            pass

        # 6. Goal reached bonus
        if wp_info.get('all_reached', False):
            reward += 50.0

        # 7. Collision penalty
        if info.get('collision', {}).get('collided', False):
            reward -= 50.0

        return reward


def create_simple_env(seed=42):
    """Create the simplest possible path following environment."""

    # Simple straight path
    simple_path = PathConfig(
        type='waypoints',
        waypoints=[
            [0, 0, -10],      # Start
            [50, 0, -10],     # Middle
            [100, 0, -10],    # End
        ],
        complexity='simple'
    )

    # No ocean current
    calm_ocean = OceanConfig(
        preset='calm',
        current_velocity=[0.0, 0.0, 0.0],
        enable_waves=False,
        time_varying=False
    )

    # No obstacles
    no_obstacles = ObstacleConfig(preset='none', count=0)

    # Flat terrain
    flat_terrain = TerrainConfig(preset='flat', depth=50.0)

    # Create world config
    world = WorldConfig(
        path=simple_path,
        ocean=calm_ocean,
        obstacles=no_obstacles,
        terrain=flat_terrain,
        seed=seed
    )

    # Create environment with minimal rewards (we'll use wrapper instead)
    env = AUVEnv(
        task='path_following',
        world=world,
        rewards=['tracking'],
        reward_weights={'tracking': 0.0}  # Disable built-in reward
    )

    # Wrap with simplified observation and improved reward
    env = SimplifiedAUVWrapper(env)

    return env


def make_env(seed=42, rank=0):
    """Create wrapped environment for vectorization."""
    def _init():
        env = create_simple_env(seed + rank)
        env.reset(seed=seed + rank)
        return Monitor(env)
    set_random_seed(seed)
    return _init


def run_manual_test(n_steps=500):
    """Test with constant forward thrust."""
    print("\n" + "=" * 60)
    print("Testing with constant forward thrust...")
    print("=" * 60)

    env = create_simple_env()
    obs, info = env.reset()

    print(f"Observation shape: {obs.shape}")
    print(f"Initial obs: {obs.round(3)}")

    total_reward = 0
    for i in range(n_steps):
        action = np.array([1.0, 0.0, 0.0])  # Full thrust
        obs, reward, term, trunc, info = env.step(action)
        total_reward += reward

        if i % 100 == 0:
            wp_info = info.get('waypoints', {})
            print(f"Step {i}: reward={reward:.3f}, total={total_reward:.2f}, "
                  f"wp={wp_info.get('current_waypoint', 0)}/{wp_info.get('total_waypoints', 0)}")

        if term or trunc:
            print(f"\nEpisode ended at step {i+1}")
            print(f"Terminated: {term}, Truncated: {trunc}")
            print(f"Total reward: {total_reward:.2f}")
            print(f"Waypoints reached: {info.get('waypoints', {}).get('all_reached', False)}")
            break

    env.close()


def run_random_test(n_episodes=5):
    """Test with random actions."""
    print("\n" + "=" * 60)
    print("Testing with random actions...")
    print("=" * 60)

    env = create_simple_env()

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
    """Train PPO on simple path following."""
    print("\n" + "=" * 60)
    print("Training PPO (v2 with improved rewards)")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Number of envs: {n_envs}")
    print("=" * 60)

    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = Path(__file__).parent / 'results' / f'simple_test_v2_{timestamp}'
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create environments
    train_env = DummyVecEnv([make_env(seed, i) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(seed + 1000, 0)])

    # Create model with tuned hyperparameters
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
        device='cpu'  # PPO is faster on CPU for MLP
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
    env = create_simple_env(seed=999)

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
    print("Simple PPO Path Following Test v2")
    print("=" * 60)
    print("\nImprovements over v1:")
    print("- Simplified observation (14D instead of 242D)")
    print("- Dense reward based on tracking errors")
    print("- Distance-based progress reward")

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
        print("FAIL: PPO did not learn effectively")


if __name__ == '__main__':
    main()

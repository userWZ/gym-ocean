"""
Quick test script for reward validation.

This script runs a short training session to quickly verify that:
1. The environment is configured correctly
2. The reward signal is reasonable
3. The agent can learn basic behavior

Usage:
    python baselines/quick_test.py --config path_following/tests/reward_test
    python baselines/quick_test.py --config path_following/tests/reward_test --timesteps 100000
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean.config import create_env_from_config, list_configs
import numpy as np


def quick_test(config_name: str, n_episodes: int = 5, render: bool = False):
    """
    Run a quick test of an environment configuration.
    
    Args:
        config_name: Configuration preset path
        n_episodes: Number of episodes to run
        render: Whether to render the environment
    """
    print("=" * 80)
    print(f"Quick Test: {config_name}")
    print("=" * 80)
    
    # Create environment
    try:
        # Enable rendering if requested
        render_mode = 'human' if render else None
        env = create_env_from_config(config_name, render_mode=render_mode)
    except Exception as e:
        print(f"Error creating environment: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\nEnvironment created successfully!")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Run test episodes
    episode_rewards = []
    episode_lengths = []
    
    print(f"\nRunning {n_episodes} random episodes...")
    if render:
        print("(Rendering enabled - visualization will appear)")
    print("-" * 80)
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        if render:
            env.render()
            time.sleep(0.1)  # Brief pause to see initial state
        
        while not done:
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
                time.sleep(0.05)  # Control rendering speed (20 FPS)
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
        
        if render and episode < n_episodes - 1:
            print("  (Press Ctrl+C to skip to next episode)")
            time.sleep(1.0)  # Pause between episodes
    
    # Summary statistics
    print("-" * 80)
    print("\nSummary Statistics (Random Policy):")
    print(f"  Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Mean length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"  Reward range: [{np.min(episode_rewards):.2f}, {np.max(episode_rewards):.2f}]")
    
    # Reward analysis
    print("\nReward Analysis:")
    mean_reward = np.mean(episode_rewards)
    if mean_reward > 0:
        print("  ✓ Positive mean reward - agent can get positive rewards")
    elif mean_reward > -10:
        print("  ✓ Near-zero mean reward - reasonable baseline")
    else:
        print("  ⚠ Very negative mean reward - might be too harsh")
    
    if np.std(episode_rewards) < 1.0:
        print("  ⚠ Very low variance - reward signal might be too weak")
    elif np.std(episode_rewards) > 100:
        print("  ⚠ Very high variance - reward signal might be too noisy")
    else:
        print("  ✓ Reasonable reward variance - signal should be learnable")
    
    env.close()
    print("\n" + "=" * 80)
    print("Test completed successfully!")
    print("=" * 80)
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Quick test for reward validation',
        epilog='Example: python baselines/quick_test.py --config path_following/tests/reward_test'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Configuration preset path (e.g., path_following/tests/reward_test)'
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=5,
        help='Number of test episodes to run'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render the environment during test'
    )
    parser.add_argument(
        '--list-configs',
        action='store_true',
        help='List all available configurations'
    )
    
    args = parser.parse_args()
    
    if args.list_configs:
        print("Available configuration presets:")
        print("=" * 80)
        for cfg in list_configs():
            print(f"  {cfg}")
        print("=" * 80)
        return
    
    success = quick_test(args.config, args.episodes, args.render)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()


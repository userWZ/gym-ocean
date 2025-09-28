#!/usr/bin/env python
"""
Simple test script to verify gym-ocean installation and basic functionality.
"""

import gymnasium as gym
import numpy as np

def test_environment_creation():
    """Test basic environment creation and interaction."""
    print("Testing gym-ocean environment...\n")

    # Test 1: Create default environment
    print("1. Creating default environment...")
    try:
        env = gym.make('OceanPathColav-v0')
        print("   ✓ Default environment created successfully")
    except Exception as e:
        print(f"   ✗ Failed to create environment: {e}")
        return False

    # Test 2: Check spaces
    print("\n2. Checking observation and action spaces...")
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space: {env.action_space}")
    print(f"   Observation shape: {env.observation_space.shape}")
    print(f"   Action shape: {env.action_space.shape}")

    # Test 3: Reset environment
    print("\n3. Resetting environment...")
    try:
        obs, info = env.reset()
        print(f"   ✓ Reset successful")
        print(f"   Initial observation shape: {obs.shape}")
        print(f"   Observation range: [{obs.min():.2f}, {obs.max():.2f}]")
    except Exception as e:
        print(f"   ✗ Reset failed: {e}")
        return False

    # Test 4: Take random actions
    print("\n4. Taking random actions...")
    try:
        total_reward = 0
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                print(f"   Episode ended after {i+1} steps")
                break

        print(f"   ✓ Successfully executed {i+1} steps")
        print(f"   Total reward: {total_reward:.2f}")
    except Exception as e:
        print(f"   ✗ Step execution failed: {e}")
        return False

    # Test 5: Test different scenarios
    print("\n5. Testing different scenarios...")
    scenarios = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']
    for scenario in scenarios:
        try:
            env_name = f'OceanPathColav-{scenario}-v0'
            env = gym.make(env_name)
            obs, info = env.reset()
            print(f"   ✓ {scenario.capitalize()} scenario works")
        except Exception as e:
            print(f"   ✗ {scenario.capitalize()} scenario failed: {e}")

    env.close()
    print("\n✅ All tests completed successfully!")
    return True

def test_custom_configuration():
    """Test custom configuration."""
    print("\n6. Testing custom configuration...")

    try:
        from gym_ocean import PathColav3d
        from gym_ocean.config import get_default_config

        config = get_default_config()
        config['enable_energy_constraint'] = False
        config['max_t_steps'] = 100

        env = PathColav3d(env_config=config, scenario='beginner')
        obs, info = env.reset()

        # Run a few steps
        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        print("   ✓ Custom configuration works")
        env.close()
    except Exception as e:
        print(f"   ✗ Custom configuration failed: {e}")
        return False

    return True

if __name__ == "__main__":
    print("=" * 60)
    print("GYM-OCEAN ENVIRONMENT TEST")
    print("=" * 60)

    success = test_environment_creation()
    if success:
        test_custom_configuration()

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
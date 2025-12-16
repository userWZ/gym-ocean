"""
Basic usage examples for gym-ocean.

This script demonstrates the new architecture:
1. 使用按任务划分的环境类
2. Using AUV class independently
3. Using navigation components
4. Using preset system
5. Using Safe RL with SafeRLWrapper (optional)

Note: Run this script from outside the project directory, or ensure
gym-ocean is installed with `pip install -e .`
"""

import numpy as np


def test_basic_environment():
    """Test the basic PathFollowingEnv environment."""
    print("=" * 60)
    print("Test 1: Basic PathFollowingEnv Environment")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # Create environment with default settings
        env = PathFollowingEnv()

        print(f"Environment created: {env.__class__.__name__}")
        print(f"  Task: {env.task_name}")
        print(f"  Action space: {env.action_space}")
        print(f"  Observation space: {env.observation_space}")

        # Reset environment
        obs, info = env.reset(seed=42)
        print(f"Environment reset")
        print(f"  Observation shape: {obs.shape}")

        # Run a few steps
        total_reward = 0
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"Ran {step+1} steps")
        print(f"  Total reward: {total_reward:.2f}")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_custom_rewards():
    """Test custom reward composition."""
    print("\n" + "=" * 60)
    print("Test 2: Custom Reward Composition")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # Create environment with custom rewards
        env = PathFollowingEnv(
            rewards=['tracking', 'obstacle_avoidance', 'energy', 'smoothness'],
            reward_weights={
                'tracking': 1.0,
                'obstacle_avoidance': 2.0,
                'energy': 0.1,
                'smoothness': 0.05,
            }
        )

        print(f"Environment with custom rewards created")
        print(f"  Reward components: {list(env.reward_composer.get_weights().keys())}")

        # Reset and step
        obs, info = env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)

        print(f"Reward breakdown:")
        if 'rewards' in info and 'reward_weighted' in info['rewards']:
            for name, value in info['rewards']['reward_weighted'].items():
                print(f"    {name}: {value:.4f}")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_safe_rl():
    """Test Safe RL with cost constraints using SafeRLWrapper."""
    print("\n" + "=" * 60)
    print("Test 3: Safe RL with Cost Constraints (SafeRLWrapper)")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper, wrap_safe_rl

        # Create base environment
        base_env = PathFollowingEnv(rewards=['tracking'])

        # Wrap with SafeRLWrapper for Safe RL support
        env = SafeRLWrapper(
            base_env,
            costs=['collision', 'velocity', 'attitude'],
            cost_limit=25.0,
        )

        print(f"Safe RL environment created using SafeRLWrapper")
        print(f"  Base env: {base_env.__class__.__name__}")
        print(f"  Cost components: {env.cost_components}")
        print(f"  Cost limit: {env.cost_limit}")

        # Reset and step
        obs, info = env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)

        print(f"Step result:")
        print(f"    Reward: {reward:.4f}")
        print(f"    Cost: {info['cost']:.4f}")
        print(f"    Episode cost: {info['episode_cost']:.4f}")
        print(f"    Cost breakdown: {info['costs']}")

        # Alternative: use wrap_safe_rl helper
        base_env2 = PathFollowingEnv()
        env2 = wrap_safe_rl(base_env2, costs=['collision'], cost_limit=50.0)
        print(f"\nAlso works with wrap_safe_rl() helper")

        env.close()
        env2.close()
        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_presets():
    """Test preset system."""
    print("\n" + "=" * 60)
    print("Test 4: Preset System")
    print("=" * 60)

    try:
        from gym_ocean import list_configs, create_env_from_config

        # List available configs
        configs = list_configs()
        print(f"Available configs: {len(configs)}")
        for config in configs[:5]:
            print(f"    - {config}")
        if len(configs) > 5:
            print(f"    ... and {len(configs) - 5} more")

        # Create environment from config
        env = create_env_from_config('curriculum/level_1')
        print(f"\nCreated environment from 'curriculum/level_1'")
        print(f"  Task: {env.task_name}")

        obs, info = env.reset(seed=42)
        print(f"  Reset successful")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_auv_class():
    """Test the AUV class directly."""
    print("\n" + "=" * 60)
    print("Test 5: AUV Class")
    print("=" * 60)

    try:
        from gym_ocean.vehicles import Remus100, AUVConfig

        # Create AUV configuration
        config = AUVConfig(
            step_size=0.1,
            mass=30.5,
            max_thrust=100.0,
        )
        print(f"AUV configuration created")
        print(f"  Mass: {config.mass} kg")
        print(f"  Max thrust: {config.max_thrust} N")

        # Create AUV
        auv = Remus100(config)
        print(f"AUV instance created")

        # Reset AUV
        state = auv.reset()
        print(f"AUV reset, state shape: {state.shape}")
        print(f"  Initial position: {auv.position}")
        print(f"  Initial attitude: {auv.attitude}")

        # Step AUV for a few timesteps
        for step in range(10):
            action = np.array([0.5, 0.1 * np.sin(step * 0.1), -0.05])
            state = auv.step(action, dt=0.1)

        print(f"AUV stepped 10 times")
        print(f"  Final position: {auv.position}")
        print(f"  Final velocity: {auv.relative_velocity}")
        print(f"  Power consumption: {auv.power_consumption:.2f} W")
        print(f"  Total energy: {auv.total_energy_consumed:.2f} J")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_navigation_components():
    """Test navigation components."""
    print("\n" + "=" * 60)
    print("Test 6: Navigation Components")
    print("=" * 60)

    try:
        from gym_ocean.navigation import PathFollower, WaypointManager

        # Create path tracker
        tracker = PathFollower(lookahead_distance=10.0)
        tracker.reset()
        print(f"Path tracker created")

        # Create waypoints
        waypoints = np.array([
            [0, 0, -10],
            [50, 0, -10],
            [100, 0, -10],
            [150, 50, -15],
            [200, 50, -20],
        ])

        # Create waypoint manager
        wp_manager = WaypointManager(waypoints, acceptance_radius=5.0)
        print(f"Waypoint manager created with {len(waypoints)} waypoints")

        # Simulate vehicle movement through waypoints
        vehicle_positions = [
            [10, 0, -10],
            [55, 0, -10],
            [105, 5, -11],
        ]

        for pos in vehicle_positions:
            info = wp_manager.update(np.array(pos))
            print(f"  Vehicle at {pos}: waypoint {info['current_waypoint']}/{info['total_waypoints']}")

        print(f"Waypoint tracking works")

        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gymnasium_registration():
    """Test Gymnasium environment registration."""
    print("\n" + "=" * 60)
    print("Test 7: Gymnasium Registration")
    print("=" * 60)

    try:
        import gym_ocean  # Force registration
        import gymnasium as gym

        # Test different registered environments
        env_ids = [
            'AUV-v0',
            'Ocean-PathFollowing-v0',
            'Ocean-Hover-v0',
            'Ocean-TrajectoryTracking-v0',
            'Ocean-Docking-v0',
            'Ocean-AreaCoverage-v0',
        ]

        for env_id in env_ids:
            env = gym.make(env_id)
            obs, info = env.reset(seed=42)
            print(f"Created: {env_id}")
            env.close()

        print(f"All Gymnasium environments work correctly!")
        return True

    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Gym-Ocean Basic Usage Examples (New Architecture)")
    print("=" * 60)

    results = []

    results.append(("Basic Environment", test_basic_environment()))
    results.append(("Custom Rewards", test_custom_rewards()))
    results.append(("Safe RL", test_safe_rl()))
    results.append(("Presets", test_presets()))
    results.append(("AUV Class", test_auv_class()))
    results.append(("Navigation", test_navigation_components()))
    results.append(("Gymnasium", test_gymnasium_registration()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {name}")

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    print(f"\nTotal: {passed_count}/{total_count} tests passed")

    if passed_count == total_count:
        print("\nAll tests passed! Gym-Ocean is working correctly.")
        print("\nNew Architecture Features:")
        print("  - PrimaryTask: Defines objectives and termination")
        print("  - RewardComposer: Flexible reward composition")
        print("  - SafeRLWrapper: Safe RL support (optional wrapper)")
        print("  - EnvironsConfig: Clean environment specification")
        print("  - Presets: Pre-defined configurations")
    else:
        print(f"\n{total_count - passed_count} test(s) failed.")


if __name__ == "__main__":
    main()

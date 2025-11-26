"""
Basic usage examples for gym-ocean.

This script demonstrates:
1. Using the legacy PathColav3d environment
2. Using new AUV class independently
3. Using navigation components
4. Using different scenarios

Note: Run this script from outside the project directory, or ensure
gym-ocean is installed with `pip install -e .`
"""

import numpy as np


def test_legacy_environment():
    """Test the legacy PathColav3d environment."""
    print("=" * 60)
    print("Test 1: Legacy PathColav3d Environment")
    print("=" * 60)
    
    try:
        import gym_ocean
        
        # Create environment
        config = gym_ocean.get_default_config()
        env = gym_ocean.PathColav3d(config, scenario="beginner")
        
        print(f"✓ Environment created: {env.__class__.__name__}")
        print(f"  Action space: {env.action_space}")
        print(f"  Observation space: {env.observation_space}")
        
        # Reset environment
        obs, info = env.reset(seed=42)
        print(f"✓ Environment reset")
        print(f"  Observation shape: {obs.shape}")
        
        # Run a few steps
        total_reward = 0
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            
            if done or truncated:
                break
        
        print(f"✓ Ran {step+1} steps")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Success: {info.get('success', False)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_new_auv():
    """Test the new AUV class."""
    print("\n" + "=" * 60)
    print("Test 2: New AUV Class")
    print("=" * 60)
    
    try:
        from gym_ocean.vehicles import AUV, AUVConfig
        
        # Create AUV configuration
        config = AUVConfig(
            step_size=0.1,
            mass=30.5,
            max_thrust=100.0,
        )
        print(f"✓ AUV configuration created")
        print(f"  Mass: {config.mass} kg")
        print(f"  Max thrust: {config.max_thrust} N")
        
        # Create AUV
        auv = AUV(config)
        print(f"✓ AUV instance created")
        
        # Reset AUV
        state = auv.reset()
        print(f"✓ AUV reset, state shape: {state.shape}")
        print(f"  Initial position: {auv.position}")
        print(f"  Initial attitude: {auv.attitude}")
        
        # Step AUV for a few timesteps
        for step in range(10):
            action = np.array([0.5, 0.1 * np.sin(step * 0.1), -0.05])
            state = auv.step(action, dt=0.1)
        
        print(f"✓ AUV stepped 10 times")
        print(f"  Final position: {auv.position}")
        print(f"  Final velocity: {auv.relative_velocity}")
        print(f"  Power consumption: {auv.power_consumption:.2f} W")
        print(f"  Total energy: {auv.total_energy_consumed:.2f} J")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_navigation_components():
    """Test navigation components."""
    print("\n" + "=" * 60)
    print("Test 3: Navigation Components")
    print("=" * 60)
    
    try:
        from gym_ocean.navigation import PathFollower, WaypointManager
        
        # Create path tracker
        tracker = PathFollower(lookahead_distance=10.0)
        tracker.reset()
        print(f"✓ Path tracker created")
        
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
        print(f"✓ Waypoint manager created with {len(waypoints)} waypoints")
        
        # Simulate vehicle movement through waypoints
        vehicle_positions = [
            [10, 0, -10],
            [55, 0, -10],
            [105, 5, -11],
        ]
        
        for pos in vehicle_positions:
            info = wp_manager.update(np.array(pos))
            print(f"  Vehicle at {pos}: waypoint {info['current_waypoint']}/{info['total_waypoints']}")
        
        print(f"✓ Waypoint tracking works")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_task_system():
    """Test task implementations."""
    print("\n" + "=" * 60)
    print("Test 4: Task System")
    print("=" * 60)
    
    try:
        from gym_ocean.envs.tasks import (
            PathFollowingTask,
            ObstacleAvoidanceTask,
            EnergyEfficiencyTask,
        )
        
        # Create tasks
        task_config = {
            'max_steps': 1000,
            'max_cross_track_error': 20.0,
            'energy_budget': 1000.0,
        }
        
        tasks = [
            PathFollowingTask(task_config),
            ObstacleAvoidanceTask(task_config),
            EnergyEfficiencyTask(task_config),
        ]
        
        for task in tasks:
            task.reset(path_length=100.0)
            print(f"✓ {task.name} created and reset")
        
        # Test reward computation
        state = {'progress': 0, 'cross_track_error': 2.0, 'heading_error': 0.1}
        next_state = {'progress': 5, 'cross_track_error': 1.5, 'heading_error': 0.05}
        action = np.array([0.5, 0.1, 0.0])
        
        for task in tasks:
            reward = task.compute_reward(state, action, next_state)
            print(f"  {task.name} reward: {reward:.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_task_environments():
    """Test task-based environment registration."""
    print("\n" + "=" * 60)
    print("Test 5: Task-based Environments (NEW)")
    print("=" * 60)
    
    try:
        import gymnasium as gym
        
        # Test different task environments
        task_envs = [
            'gym_ocean/Ocean-PathFollowing-v0',
            'gym_ocean/Ocean-ObstacleAvoidance-v0',
            'gym_ocean/Ocean-EnergyEfficiency-v0',
        ]
        
        for env_id in task_envs:
            env = gym.make(env_id)
            obs, info = env.reset(seed=42)
            
            task_name = env_id.split('-')[1]
            print(f"✓ {task_name} environment created and reset")
            print(f"  Environment ID: {env_id}")
            print(f"  Observation shape: {obs.shape}")
            
            # Run a few steps
            for _ in range(5):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            
            env.close()
        
        print("✓ All task environments work correctly!")
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Gym-Ocean Basic Usage Examples")
    print("=" * 60)
    
    results = []
    
    results.append(("Legacy Environment", test_legacy_environment()))
    results.append(("New AUV Class", test_new_auv()))
    results.append(("Navigation Components", test_navigation_components()))
    results.append(("Task System", test_task_system()))
    results.append(("Task Environments (NEW)", test_task_environments()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 All tests passed! Gym-Ocean is working correctly.")
        print("\n💡 New Feature: Each task is now a separate Gymnasium environment!")
        print("   - gym_ocean/Ocean-PathFollowing-v0")
        print("   - gym_ocean/Ocean-ObstacleAvoidance-v0")
        print("   - gym_ocean/Ocean-EnergyEfficiency-v0")
        print("\n   Run 'python examples/task_environments_demo.py' for more details.")
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed.")


if __name__ == "__main__":
    main()


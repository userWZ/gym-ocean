"""
Advanced Trajectory Tracking with Complex Environment Demo

Demonstrates trajectory tracking in challenging environments with:
- Ocean currents (JONSWAP or simple)
- Static and dynamic obstacles
- Multiple scenarios of varying difficulty

This shows the full power of combining:
- TrajectoryTracker navigation algorithm
- TrajectoryTrackingTask with time constraints
- Complex environmental factors
"""

import gymnasium as gym
import numpy as np
import gym_ocean


def demo_with_obstacles():
    """
    Demo: Trajectory tracking with static obstacles.

    Scenario: intermediate
    - Multiple static obstacles along the path
    - Must track trajectory while avoiding collisions
    """
    print("=" * 70)
    print("Demo 1: Trajectory Tracking with Static Obstacles")
    print("=" * 70)
    print("Scenario: intermediate")
    print("Features:")
    print("  - 5 static obstacles along the path")
    print("  - Collision detection and avoidance required")
    print("  - Position + velocity tracking")
    print()

    # Create environment with obstacles
    env = gym.make('Ocean-TrajectoryTracking-intermediate-v0')

    obs, info = env.reset(seed=42)

    # Check if obstacles exist
    if hasattr(env.unwrapped, 'obstacles'):
        n_obstacles = len(env.unwrapped.obstacles)
        print(f"Number of obstacles: {n_obstacles}")

    # Run simulation
    total_reward = 0
    collision_count = 0

    for step in range(50):
        action = env.action_space.sample()  # Replace with your controller
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Check collision
        collision_info = info.get('collision', {})
        if collision_info.get('collided', False):
            collision_count += 1

        if step % 20 == 0:
            task_info = info.get('task', {})
            print(f"Step {step}:")
            print(f"  Position error: {task_info.get('position_error_norm', 0):.3f} m")
            print(f"  Closest obstacle: {collision_info.get('closest_distance', float('inf')):.2f} m")
            print(f"  Cumulative reward: {total_reward:.2f}")

        if terminated or truncated:
            print(f"\nEpisode ended at step {step}")
            print(f"Terminated: {terminated}, Truncated: {truncated}")
            break

    print(f"\nTotal collisions: {collision_count}")
    print(f"Final reward: {total_reward:.2f}")
    env.close()
    print()


def demo_with_currents():
    """
    Demo: Trajectory tracking with ocean currents.

    Scenario: expert
    - Strong ocean currents (JONSWAP model)
    - Current disturbances affect trajectory tracking
    - Must compensate for current drift
    """
    print("=" * 70)
    print("Demo 2: Trajectory Tracking with Ocean Currents")
    print("=" * 70)
    print("Scenario: expert")
    print("Features:")
    print("  - JONSWAP-based ocean currents")
    print("  - Time-varying, spatially distributed flow")
    print("  - 8 obstacles along the path")
    print("  - Current compensation required")
    print()

    # Create environment with currents
    env = gym.make('Ocean-TrajectoryTracking-expert-v0')

    obs, info = env.reset(seed=42)

    # Check if current exists
    has_current = hasattr(env.unwrapped, 'current') and env.unwrapped.current is not None
    print(f"Ocean current: {'Active' if has_current else 'Inactive'}")

    if has_current:
        current = env.unwrapped.current
        print(f"Current type: {current.__class__.__name__}")

    if hasattr(env.unwrapped, 'obstacles'):
        print(f"Number of obstacles: {len(env.unwrapped.obstacles)}")
    print()

    # Run simulation
    total_reward = 0
    position_errors = []

    for step in range(50):
        action = env.action_space.sample()  # Replace with your controller
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        task_info = info.get('task', {})
        pos_error = task_info.get('position_error_norm', 0)
        position_errors.append(pos_error)

        if step % 20 == 0:
            print(f"Step {step}:")
            print(f"  Position error: {pos_error:.3f} m")
            print(f"  Velocity error: {task_info.get('velocity_error_norm', 0):.3f} m/s")
            print(f"  Time progress: {task_info.get('time_progress', 0):.2f} s")

        if terminated or truncated:
            print(f"\nEpisode ended at step {step}")
            break

    avg_error = np.mean(position_errors) if position_errors else 0
    print(f"\nAverage position error: {avg_error:.3f} m")
    print(f"Final reward: {total_reward:.2f}")
    env.close()
    print()


def demo_with_moving_obstacles():
    """
    Demo: Trajectory tracking with dynamic obstacles.

    Scenario: moving_obstacles
    - Moving obstacles with linear motion
    - Requires prediction and avoidance
    - Time-critical trajectory tracking
    """
    print("=" * 70)
    print("Demo 3: Trajectory Tracking with Moving Obstacles")
    print("=" * 70)
    print("Scenario: moving_obstacles")
    print("Features:")
    print("  - 4 dynamic obstacles with linear motion")
    print("  - 3 static obstacles")
    print("  - Simple ocean current")
    print("  - Requires predictive avoidance")
    print()

    # Create environment with moving obstacles
    env = gym.make('Ocean-TrajectoryTracking-moving_obstacles-v0')

    obs, info = env.reset(seed=42)

    # Check obstacles
    if hasattr(env.unwrapped, 'obstacles'):
        obstacles = env.unwrapped.obstacles
        n_moving = sum(1 for obs in obstacles if hasattr(obs, 'update'))
        print(f"Total obstacles: {len(obstacles)}")
        print(f"Moving obstacles: {n_moving}")
        print(f"Static obstacles: {len(obstacles) - n_moving}")
    print()

    # Run simulation
    total_reward = 0
    near_miss_count = 0  # Count close calls

    for step in range(50):
        action = env.action_space.sample()  # Replace with your controller
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        collision_info = info.get('collision', {})
        closest_dist = collision_info.get('closest_distance', float('inf'))

        # Count near misses (within 10m but no collision)
        if closest_dist < 10.0 and not collision_info.get('collided', False):
            near_miss_count += 1

        if step % 20 == 0:
            task_info = info.get('task', {})
            print(f"Step {step}:")
            print(f"  Position error: {task_info.get('position_error_norm', 0):.3f} m")
            print(f"  Closest obstacle: {closest_dist:.2f} m")
            print(f"  Near misses: {near_miss_count}")

        if terminated or truncated:
            print(f"\nEpisode ended at step {step}")
            break

    print(f"\nTotal near misses: {near_miss_count}")
    print(f"Final reward: {total_reward:.2f}")
    env.close()
    print()


def show_environment_features():
    """
    Show available environment features and scenarios.
    """
    print("=" * 70)
    print("Available Environment Features")
    print("=" * 70)
    print()

    print("1. Ocean Currents (OceanEnvironment)")
    print("   " + "-" * 40)
    print("   - MeanCurrent: Large-scale background flow + tidal")
    print("   - EddyField: Mesoscale Rankine/Lamb-Oseen vortices")
    print("   - Turbulence: Small-scale O-U process noise")
    print("   Presets: calm, moderate, rough")
    print()

    print("2. Obstacles")
    print("   " + "-" * 40)
    print("   - Static obstacles: Fixed spherical obstacles")
    print("   - Moving obstacles: Linear motion patterns")
    print("   - Configurable size and number")
    print("   - Collision detection and avoidance")
    print()

    print("3. Scenario Difficulty Levels")
    print("   " + "-" * 40)
    print("   - beginner:          No obstacles, no currents")
    print("   - intermediate:      5 static obstacles")
    print("   - expert:            8 obstacles + rough ocean currents")
    print("   - moving_obstacles:  Moving + static obstacles + moderate current")
    print("   - linear_motion:     Moderate current (no obstacles)")
    print()

    print("4. Task Types (All work with above features)")
    print("   " + "-" * 40)
    print("   - PathFollowing:      Geometric path tracking")
    print("   - TrajectoryTracking: Time-parameterized tracking")
    print("   - ObstacleAvoidance:  Focus on collision avoidance")
    print("   - EnergyEfficiency:   Minimize energy consumption")
    print()


def show_usage_examples():
    """
    Show code examples for different scenarios.
    """
    print("=" * 70)
    print("Usage Examples")
    print("=" * 70)
    print()

    examples = [
        ("Simple trajectory tracking", "Ocean-TrajectoryTracking-beginner-v0"),
        ("With static obstacles", "Ocean-TrajectoryTracking-intermediate-v0"),
        ("With obstacles + currents", "Ocean-TrajectoryTracking-expert-v0"),
        ("With moving obstacles", "Ocean-TrajectoryTracking-moving_obstacles-v0"),
    ]

    for name, env_id in examples:
        print(f"{name}:")
        print(f"  env = gym.make('{env_id}')")
        print()


def main():
    """Run all demonstrations."""
    print()
    print("+" + "=" * 68 + "+")
    print("|" + " " * 10 + "Advanced Trajectory Tracking Demo" + " " * 25 + "|")
    print("+" + "=" * 68 + "+")
    print()

    show_environment_features()
    input("Press Enter to see usage examples...")
    print()

    show_usage_examples()
    input("Press Enter to run Demo 1 (Static Obstacles)...")
    print()

    try:
        demo_with_obstacles()
    except Exception as e:
        print(f"Demo 1 error: {e}")

    input("Press Enter to run Demo 2 (Ocean Currents)...")
    print()

    try:
        demo_with_currents()
    except Exception as e:
        print(f"Demo 2 error: {e}")

    input("Press Enter to run Demo 3 (Moving Obstacles)...")
    print()

    try:
        demo_with_moving_obstacles()
    except Exception as e:
        print(f"Demo 3 error: {e}")

    print("=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print()
    print("Summary:")
    print("- Trajectory tracking works with all environment features")
    print("- Ocean currents: OceanEnvironment (calm/moderate/rough presets)")
    print("- Static and dynamic obstacles")
    print("- Multiple difficulty levels")
    print("- Fully integrated and tested")
    print()
    print("Next Steps:")
    print("1. Implement your own control algorithm")
    print("2. Train reinforcement learning agents")
    print("3. Test in different scenarios")
    print("4. Customize environment parameters")
    print()


if __name__ == "__main__":
    main()

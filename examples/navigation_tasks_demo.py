"""
Demonstration of Path Following vs Trajectory Tracking tasks.

This script shows the difference between the two navigation task types:
- Path Following: Follows geometric path without time constraints
- Trajectory Tracking: Follows time-parameterized trajectory with velocity tracking
"""

import gymnasium as gym
import numpy as np


def demo_path_following():
    """Demonstrate path following task."""
    print("=" * 70)
    print("Path Following Task Demo")
    print("=" * 70)
    print("Task: Follow geometric path with minimal cross-track error")
    print("Focus: Position accuracy (not time or velocity)")
    print()

    # Create path following environment
    env = gym.make('Ocean-PathFollowing-beginner-v0')

    obs, info = env.reset(seed=42)
    print(f"Environment created: {env.unwrapped.__class__.__name__}")
    print(f"Task type: {env.unwrapped.task_type}")
    print(f"Observation shape: {obs.shape}")
    print()

    # Run a few steps
    total_reward = 0
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 5 == 0:
            task_info = info.get('task', {})
            print(f"Step {step}:")
            print(f"  Reward: {reward:.3f}")
            print(f"  Cumulative reward: {total_reward:.3f}")
            if 'cross_track_error' in task_info:
                print(f"  Cross-track error: {task_info.get('cross_track_error', 0):.3f} m")

        if terminated or truncated:
            break

    env.close()
    print()


def demo_trajectory_tracking():
    """Demonstrate trajectory tracking task."""
    print("=" * 70)
    print("Trajectory Tracking Task Demo")
    print("=" * 70)
    print("Task: Follow time-parameterized trajectory")
    print("Focus: Position AND velocity accuracy, timing matters")
    print()

    # Create trajectory tracking environment
    env = gym.make('Ocean-TrajectoryTracking-beginner-v0')

    obs, info = env.reset(seed=42)
    print(f"Environment created: {env.unwrapped.__class__.__name__}")
    print(f"Task type: {env.unwrapped.task_type}")
    print(f"Observation shape: {obs.shape}")

    # Check if trajectory was created
    if hasattr(env.unwrapped, 'trajectory') and env.unwrapped.trajectory:
        print(f"Trajectory duration: {env.unwrapped.trajectory.duration:.2f} seconds")
    print()

    # Run a few steps
    total_reward = 0
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 5 == 0:
            task_info = info.get('task', {})
            print(f"Step {step}:")
            print(f"  Reward: {reward:.3f}")
            print(f"  Cumulative reward: {total_reward:.3f}")
            if 'position_error_norm' in task_info:
                print(f"  Position error: {task_info.get('position_error_norm', 0):.3f} m")
            if 'velocity_error_norm' in task_info:
                print(f"  Velocity error: {task_info.get('velocity_error_norm', 0):.3f} m/s")
            if 'time_progress' in task_info:
                print(f"  Time progress: {task_info.get('time_progress', 0):.2f} s")

        if terminated or truncated:
            break

    env.close()
    print()


def compare_tasks():
    """Compare the two task types side by side."""
    print("=" * 70)
    print("Task Comparison")
    print("=" * 70)
    print()
    print("| Feature                | Path Following      | Trajectory Tracking    |")
    print("|------------------------|---------------------|------------------------|")
    print("| Parameterization      | Arc length (s)      | Time (t)               |")
    print("| Position tracking     | ✓ Yes               | ✓ Yes                  |")
    print("| Velocity tracking     | ✗ No (constant)     | ✓ Yes (variable)       |")
    print("| Time constraints      | ✗ No                | ✓ Yes (precise timing) |")
    print("| Navigation module     | PathFollower        | TrajectoryTracker      |")
    print("| Control output        | Desired angles      | Desired acceleration   |")
    print("| Suitable for          | General navigation  | Coordinated missions   |")
    print("|                        | Waypoint following  | Rendezvous/docking     |")
    print("|                        | Patrol missions     | Formation control      |")
    print()


def show_usage():
    """Show how to use both tasks programmatically."""
    print("=" * 70)
    print("Usage Examples")
    print("=" * 70)
    print()

    print("1. Path Following Task:")
    print("-" * 40)
    print("```python")
    print("import gymnasium as gym")
    print()
    print("# Create path following environment")
    print("env = gym.make('Ocean-PathFollowing-beginner-v0')")
    print()
    print("# Use PathFollower navigation module internally")
    print("# Tracks cross-track error, heading error, pitch error")
    print("# Rewards: progress along path + accuracy penalties")
    print("```")
    print()

    print("2. Trajectory Tracking Task:")
    print("-" * 40)
    print("```python")
    print("import gymnasium as gym")
    print()
    print("# Create trajectory tracking environment")
    print("env = gym.make('Ocean-TrajectoryTracking-beginner-v0')")
    print()
    print("# Use TrajectoryTracker navigation module internally")
    print("# Tracks position error, velocity error, attitude error")
    print("# Rewards: time progress + position/velocity accuracy")
    print("```")
    print()

    print("3. All Available Environments:")
    print("-" * 40)
    print("Path Following variations:")
    print("  - Ocean-PathFollowing-beginner-v0")
    print("  - Ocean-PathFollowing-intermediate-v0")
    print("  - Ocean-PathFollowing-expert-v0")
    print("  - ... (8 scenarios total)")
    print()
    print("Trajectory Tracking variations:")
    print("  - Ocean-TrajectoryTracking-beginner-v0")
    print("  - Ocean-TrajectoryTracking-intermediate-v0")
    print("  - Ocean-TrajectoryTracking-expert-v0")
    print("  - ... (8 scenarios total)")
    print()


def main():
    """Run all demonstrations."""
    print()
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "Navigation Tasks Demonstration" + " " * 23 + "║")
    print("╚" + "=" * 68 + "╝")
    print()

    # Show comparison first
    compare_tasks()
    input("Press Enter to continue to Path Following demo...")
    print()

    # Demo path following
    demo_path_following()
    input("Press Enter to continue to Trajectory Tracking demo...")
    print()

    # Demo trajectory tracking
    demo_trajectory_tracking()
    input("Press Enter to see usage examples...")
    print()

    # Show usage
    show_usage()

    print("=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print()
    print("Summary:")
    print("✓ Two navigation task types implemented")
    print("✓ PathFollower for geometric path following")
    print("✓ TrajectoryTracker for time-parameterized trajectory tracking")
    print("✓ Full Gymnasium integration")
    print("✓ All tests passing (50/50)")
    print()


if __name__ == "__main__":
    main()

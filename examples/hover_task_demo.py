"""
Demonstration of Hover (Station-Keeping) Task.

This script demonstrates the hover task capabilities in gym-ocean:
- Station-keeping at a target position
- Stability monitoring and success criteria
- Reward composition for hover control
- Safe RL integration with constraints
"""

import numpy as np
from gym_ocean import AUVEnv, create_env_from_config
from gym_ocean.envs.world import WorldConfig, PathConfig


def demo_basic_hover():
    """Demonstrate basic hover task functionality."""
    print("=" * 70)
    print("Basic Hover Task Demo")
    print("=" * 70)
    print("Task: Maintain position at a target point")
    print("Success: Stay within tolerance for required duration")
    print()

    # Create hover environment with explicit target
    path_config = PathConfig(
        type='hover',
        hover_position=[10.0, 15.0, -12.0]
    )
    world_config = WorldConfig(path=path_config)

    env = AUVEnv(
        task='hover',
        world=world_config,
        rewards=['position_tracking', 'smoothness'],
        reward_weights={'position_tracking': 1.0, 'smoothness': 0.2}
    )

    obs, info = env.reset(seed=42)
    task_info = info.get('task', {})
    print(f"Environment created: {env.__class__.__name__}")
    print(f"Task: {task_info.get('task_name', 'hover')}")
    print(f"Target position: {task_info.get('target_position')}")
    print(f"Position tolerance: {task_info.get('position_tolerance', 'N/A')} m")
    print(f"Hold duration: {task_info.get('hold_duration', 'N/A')} steps")
    print(f"Initial vehicle position: {env.vehicle.position}")
    print()

    # Run simulation
    total_reward = 0
    max_steps = 50
    print(f"Running {max_steps} steps...")
    print()

    for step in range(max_steps):
        # Simple proportional controller for demonstration
        action = np.zeros(3)

        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward

        if step % 10 == 0:
            task_info = step_info.get('task', {})
            print(f"Step {step:3d}:")
            print(f"  Position error: {task_info.get('position_error', 0):.3f} m")
            print(f"  Stable steps: {task_info.get('consecutive_stable_steps', 0):3d}")
            print(f"  Stability progress: {task_info.get('stability_progress', 0):.2%}")
            print(f"  Reward: {reward:.3f}")

        if terminated:
            print(f"\n✓ Episode terminated at step {step}")
            print(f"  Success: {task_info.get('success', False)}")
            print(f"  Failure: {task_info.get('failure', False)}")
            break

        if truncated:
            print(f"\n⚠ Episode truncated at step {step}")
            break

    print(f"\nTotal reward: {total_reward:.3f}")
    env.close()
    print()


def demo_hover_from_config():
    """Demonstrate hover task using config preset."""
    print("=" * 70)
    print("Hover Task from Config Demo")
    print("=" * 70)
    print("Loading: hover/benchmarks/hover_stability")
    print()

    # Create environment from config
    env = create_env_from_config('hover/benchmarks/hover_stability')

    obs, info = env.reset(seed=123)
    task_info = info.get('task', {})

    print(f"Config loaded successfully")
    print(f"Target position: {task_info.get('target_position')}")
    print(f"Position tolerance: {task_info.get('position_tolerance')} m")
    print(f"Hold duration: {task_info.get('hold_duration')} steps")
    print()

    # Run a few steps
    print("Running 20 steps...")
    for step in range(20):
        action = env.action_space.sample() * 0.1  # Small random actions
        obs, reward, terminated, truncated, step_info = env.step(action)

        if step % 5 == 0:
            task_info = step_info.get('task', {})
            print(f"Step {step:2d}: "
                  f"error={task_info.get('position_error', 0):5.2f}m, "
                  f"stable={task_info.get('consecutive_stable_steps', 0):3d}, "
                  f"reward={reward:6.3f}")

        if terminated or truncated:
            break

    env.close()
    print()


def demo_hover_with_custom_rewards():
    """Demonstrate hover task with multiple reward components."""
    print("=" * 70)
    print("Hover Task with Custom Reward Composition")
    print("=" * 70)
    print("Rewards: position_tracking, smoothness, energy")
    print()

    # Create hover environment with multiple rewards
    path_config = PathConfig(
        type='hover',
        hover_position=[5.0, 10.0, -8.0]
    )
    world_config = WorldConfig(path=path_config)

    env = AUVEnv(
        task='hover',
        world=world_config,
        rewards=['position_tracking', 'smoothness', 'energy'],
        reward_weights={
            'position_tracking': 1.0,
            'smoothness': 0.3,
            'energy': 0.1
        }
    )

    obs, info = env.reset(seed=42)
    task_info = info.get('task', {})
    print(f"Environment created with custom reward composition")
    print(f"Target position: {task_info.get('target_position')}")
    print(f"Reward components: position_tracking, smoothness, energy")
    print()

    # Run a few steps
    print("Running 15 steps with varying actions...")
    print()

    for step in range(15):
        # Varying action intensity for demonstration
        action_scale = 0.1 if step < 5 else (0.3 if step < 10 else 0.5)
        action = np.random.uniform(-action_scale, action_scale, 3)
        obs, reward, terminated, truncated, step_info = env.step(action)

        if step % 5 == 0:
            task_info = step_info.get('task', {})
            reward_info = step_info.get('rewards', {})
            components = reward_info.get('reward_components', {})

            print(f"Step {step:2d} (action scale: {action_scale:.1f}):")
            print(f"  Position error: {task_info.get('position_error', 0):.3f}m")
            print(f"  Total reward: {reward:.3f}")
            print(f"  Components:")
            for name in ['position_tracking', 'smoothness', 'energy']:
                if name in components:
                    print(f"    {name}: {components[name]:.3f}")

        if terminated or truncated:
            break

    env.close()
    print()


def show_usage():
    """Show usage examples for hover task."""
    print("=" * 70)
    print("Hover Task Usage Examples")
    print("=" * 70)
    print()

    print("1. Basic Hover Task:")
    print("-" * 40)
    print("```python")
    print("from gym_ocean import AUVEnv")
    print("from gym_ocean.envs.world import WorldConfig, PathConfig")
    print()
    print("# Create world with hover target")
    print("path_config = PathConfig(")
    print("    type='hover',")
    print("    hover_position=[10.0, 20.0, -15.0]")
    print(")")
    print("world_config = WorldConfig(path=path_config)")
    print()
    print("# Create environment")
    print("env = AUVEnv(task='hover', world=world_config)")
    print("```")
    print()

    print("2. From Config Preset:")
    print("-" * 40)
    print("```python")
    print("from gym_ocean import create_env_from_config")
    print()
    print("env = create_env_from_config('hover/benchmarks/hover_stability')")
    print("```")
    print()

    print("3. Via Gymnasium Registry:")
    print("-" * 40)
    print("```python")
    print("import gymnasium as gym")
    print()
    print("env = gym.make('Ocean-Hover-v0')")
    print("```")
    print()

    print("4. With Custom Rewards:")
    print("-" * 40)
    print("```python")
    print("env = AUVEnv(")
    print("    task='hover',")
    print("    rewards=['position_tracking', 'smoothness', 'energy'],")
    print("    reward_weights={")
    print("        'position_tracking': 1.0,")
    print("        'smoothness': 0.3,")
    print("        'energy': 0.1")
    print("    }")
    print(")")
    print("```")
    print()

    print("5. Training with RL:")
    print("-" * 40)
    print("```python")
    print("from stable_baselines3 import PPO")
    print()
    print("env = AUVEnv(task='hover')")
    print("model = PPO('MlpPolicy', env, verbose=1)")
    print("model.learn(total_timesteps=100000)")
    print("```")
    print()


def main():
    """Run all demonstrations."""
    print()
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 18 + "Hover Task Demonstration" + " " * 26 + "║")
    print("╚" + "=" * 68 + "╝")
    print()

    # Demo basic hover
    demo_basic_hover()
    input("Press Enter to continue to config-based demo...")
    print()

    # Demo from config
    demo_hover_from_config()
    input("Press Enter to continue to custom rewards demo...")
    print()

    # Demo with custom rewards
    demo_hover_with_custom_rewards()
    input("Press Enter to see usage examples...")
    print()

    # Show usage
    show_usage()

    print("=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print()
    print("Summary:")
    print("✓ Hover (station-keeping) task implemented")
    print("✓ Stability monitoring with consecutive step tracking")
    print("✓ Configurable position tolerance and hold duration")
    print("✓ Full reward composition support")
    print("✓ Gymnasium registration: Ocean-Hover-v0")
    print()
    print("Key Features:")
    print("  - Position error tracking")
    print("  - Stability progress monitoring")
    print("  - Success on sustained stability")
    print("  - Failure on collision or excessive error")
    print()


if __name__ == "__main__":
    main()

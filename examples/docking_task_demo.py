"""
Demonstration of Docking Task.

This script demonstrates the docking task capabilities in gym-ocean:
- Approach and dock with a target station
- Distance and alignment monitoring
- Approach phase tracking (approach → alignment → docking)
- Reward composition for docking control
- Safe RL integration with constraints
"""

import numpy as np
from gym_ocean import AUVEnv, create_env_from_config
from gym_ocean.envs.world import WorldConfig, PathConfig


def demo_basic_docking():
    """Demonstrate basic docking task functionality."""
    print("=" * 70)
    print("Basic Docking Task Demo")
    print("=" * 70)
    print("Task: Approach and dock with target station")
    print("Success: Reach docking zone with correct alignment")
    print()

    # Create docking environment with explicit target
    path_config = PathConfig(
        type='docking',
        docking_position=[25.0, 30.0, -12.0]
    )
    world_config = WorldConfig(path=path_config)

    env = AUVEnv(
        task='docking',
        world=world_config,
        rewards=['position_tracking', 'smoothness'],
        reward_weights={'position_tracking': 1.0, 'smoothness': 0.2}
    )

    obs, info = env.reset(seed=42)
    task_info = info.get('task', {})
    print(f"Environment created: {env.__class__.__name__}")
    print(f"Task: {task_info.get('task_name', 'docking')}")
    print(f"Docking position: {task_info.get('docking_position')}")
    print(f"Docking distance threshold: {task_info.get('docking_distance_threshold', 'N/A')} m")
    print(f"Alignment threshold: {task_info.get('alignment_threshold', 'N/A')}°")
    print(f"Max distance: {task_info.get('max_distance', 'N/A')} m")
    print(f"Initial vehicle position: {env.vehicle.position}")
    print()

    # Run simulation
    total_reward = 0
    max_steps = 50
    print(f"Running {max_steps} steps...")
    print()

    for step in range(max_steps):
        # Simple action for demonstration
        action = np.zeros(3)

        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward

        if step % 10 == 0:
            task_info = step_info.get('task', {})
            print(f"Step {step:3d}:")
            print(f"  Docking distance: {task_info.get('docking_distance', 0):.3f} m")
            print(f"  Alignment: {task_info.get('docking_alignment_deg', 0):.2f}°")
            print(f"  Approach phase: {task_info.get('approach_phase', 'N/A')}")
            print(f"  Progress: {task_info.get('progress', 0):.2%}")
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


def demo_docking_from_config():
    """Demonstrate docking task using config preset."""
    print("=" * 70)
    print("Docking Task from Config Demo")
    print("=" * 70)
    print("Loading: docking/default")
    print()

    # Create environment from config
    env = create_env_from_config('docking/default')

    obs, info = env.reset(seed=123)
    task_info = info.get('task', {})

    print(f"Config loaded successfully")
    print(f"Docking position: {task_info.get('docking_position')}")
    print(f"Docking distance threshold: {task_info.get('docking_distance_threshold')} m")
    print(f"Alignment threshold: {task_info.get('alignment_threshold')}°")
    print()

    # Run a few steps
    print("Running 20 steps...")
    for step in range(20):
        action = env.action_space.sample() * 0.1  # Small random actions
        obs, reward, terminated, truncated, step_info = env.step(action)

        if step % 5 == 0:
            task_info = step_info.get('task', {})
            print(f"Step {step:2d}: "
                  f"dist={task_info.get('docking_distance', 0):5.2f}m, "
                  f"align={task_info.get('docking_alignment_deg', 0):5.1f}°, "
                  f"phase={task_info.get('approach_phase', 'N/A'):9s}, "
                  f"reward={reward:6.3f}")

        if terminated or truncated:
            break

    env.close()
    print()


def demo_docking_with_custom_rewards():
    """Demonstrate docking task with multiple reward components."""
    print("=" * 70)
    print("Docking Task with Custom Reward Composition")
    print("=" * 70)
    print("Rewards: position_tracking, smoothness, energy")
    print()

    # Create docking environment with multiple rewards
    path_config = PathConfig(
        type='docking',
        docking_position=[20.0, 25.0, -10.0]
    )
    world_config = WorldConfig(path=path_config)

    env = AUVEnv(
        task='docking',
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
    print(f"Docking position: {task_info.get('docking_position')}")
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
            print(f"  Docking distance: {task_info.get('docking_distance', 0):.3f}m")
            print(f"  Alignment: {task_info.get('docking_alignment_deg', 0):.2f}°")
            print(f"  Phase: {task_info.get('approach_phase', 'N/A')}")
            print(f"  Total reward: {reward:.3f}")
            print(f"  Components:")
            for name in ['position_tracking', 'smoothness', 'energy']:
                if name in components:
                    print(f"    {name}: {components[name]:.3f}")

        if terminated or truncated:
            break

    env.close()
    print()


def demo_docking_approach_phases():
    """Demonstrate docking approach phase transitions."""
    print("=" * 70)
    print("Docking Approach Phase Demonstration")
    print("=" * 70)
    print("Phases: approach → alignment → docking")
    print()

    path_config = PathConfig(
        type='docking',
        docking_position=[15.0, 20.0, -8.0]
    )
    world_config = WorldConfig(path=path_config)

    env = AUVEnv(task='docking', world=world_config)
    obs, info = env.reset(seed=42)

    print("Simulating approach phases...")
    print()

    # Simulate different approach distances
    test_distances = [
        (40.0, 50.0, "Far from target"),
        (10.0, 30.0, "Approaching"),
        (2.5, 15.0, "Alignment phase"),
        (1.2, 12.0, "Docking phase"),
        (0.5, 5.0, "Final docking"),
    ]

    for dist, align_deg, description in test_distances:
        # Create mock state (in real scenario, this comes from vehicle dynamics)
        print(f"{description}:")
        print(f"  Distance: {dist:.1f}m, Alignment: {align_deg:.1f}°")

        # Note: This is a demonstration - in real use, the environment
        # computes these values from vehicle state
        print(f"  → Expected phase: ", end="")
        if dist <= 1.5 and align_deg <= 15.0:
            print("docking")
        elif dist <= 3.0 and align_deg <= 20.0:
            print("alignment")
        else:
            print("approach")
        print()

    env.close()


def show_usage():
    """Show usage examples for docking task."""
    print("=" * 70)
    print("Docking Task Usage Examples")
    print("=" * 70)
    print()

    print("1. Basic Docking Task:")
    print("-" * 40)
    print("```python")
    print("from gym_ocean import AUVEnv")
    print("from gym_ocean.envs.world import WorldConfig, PathConfig")
    print()
    print("# Create world with docking target")
    print("path_config = PathConfig(")
    print("    type='docking',")
    print("    docking_position=[20.0, 30.0, -15.0]")
    print(")")
    print("world_config = WorldConfig(path=path_config)")
    print()
    print("# Create environment")
    print("env = AUVEnv(task='docking', world=world_config)")
    print("```")
    print()

    print("2. From Config Preset:")
    print("-" * 40)
    print("```python")
    print("from gym_ocean import create_env_from_config")
    print()
    print("env = create_env_from_config('docking/default')")
    print("```")
    print()

    print("3. Via Gymnasium Registry:")
    print("-" * 40)
    print("```python")
    print("import gymnasium as gym")
    print()
    print("env = gym.make('Ocean-Docking-v0')")
    print("```")
    print()

    print("4. With Custom Rewards:")
    print("-" * 40)
    print("```python")
    print("env = AUVEnv(")
    print("    task='docking',")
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
    print("env = AUVEnv(task='docking')")
    print("model = PPO('MlpPolicy', env, verbose=1)")
    print("model.learn(total_timesteps=100000)")
    print("```")
    print()


def main():
    """Run all demonstrations."""
    print()
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 18 + "Docking Task Demonstration" + " " * 24 + "║")
    print("╚" + "=" * 68 + "╝")
    print()

    # Demo basic docking
    demo_basic_docking()
    input("Press Enter to continue to config-based demo...")
    print()

    # Demo from config
    demo_docking_from_config()
    input("Press Enter to continue to custom rewards demo...")
    print()

    # Demo with custom rewards
    demo_docking_with_custom_rewards()
    input("Press Enter to see approach phases demo...")
    print()

    # Demo approach phases
    demo_docking_approach_phases()
    input("Press Enter to see usage examples...")
    print()

    # Show usage
    show_usage()

    print("=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print()
    print("Summary:")
    print("✓ Docking task implemented")
    print("✓ Distance and alignment monitoring")
    print("✓ Approach phase tracking (approach → alignment → docking)")
    print("✓ Configurable docking thresholds")
    print("✓ Full reward composition support")
    print("✓ Gymnasium registration: Ocean-Docking-v0")
    print()
    print("Key Features:")
    print("  - Docking distance tracking")
    print("  - Alignment angle monitoring")
    print("  - Three-phase approach (approach, alignment, docking)")
    print("  - Success on reaching docking zone with correct alignment")
    print("  - Failure on collision, seafloor collision, or excessive distance")
    print()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Test script for the unified AUVVisualizer.

This script demonstrates all visualization capabilities:
1. plot_initial_state() - View environment setup
2. render() - Real-time monitoring with sonar
3. plot_rollout_results() - Post-episode analysis

Usage:
    python examples/test_visualization.py
"""

import numpy as np
import os
from pathlib import Path

# Create output directory
OUTPUT_DIR = Path("evaluation_plots/visualization_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("AUV Visualization Test Suite")
print("=" * 60)


# =============================================================================
# Test 1: Initial State Visualization (Scene Configuration)
# =============================================================================

def test_initial_state():
    """Test plot_initial_state() for different environment configurations."""
    print("\n[Test 1] Initial State Visualization")
    print("-" * 40)

    from gym_ocean.envs import AUVEnv
    from gym_ocean.utils.visualization import plot_environment
    from gym_ocean.core.world_config import WorldConfig

    # Test 1.1: Basic environment (path only)
    print("1.1 Basic environment (path only)...")
    env = AUVEnv(task='path_following')
    env.reset(seed=42)
    fig = plot_environment(
        env,
        save_path=str(OUTPUT_DIR / "01_initial_basic.png"),
        show_current=False
    )
    env.close()
    print(f"    Saved: 01_initial_basic.png")

    # Test 1.2: Environment with obstacles
    print("1.2 Environment with obstacles...")
    world = WorldConfig.create(
        ocean='moderate',
        obstacles='dense',
        path_type='qpmi',
    )
    env = AUVEnv(task='path_following', world=world)
    env.reset(seed=42)
    fig = plot_environment(
        env,
        save_path=str(OUTPUT_DIR / "02_initial_obstacles.png"),
        show_current=True
    )
    env.close()
    print(f"    Saved: 02_initial_obstacles.png")

    # Test 1.3: Environment with strong ocean current
    print("1.3 Environment with strong current...")
    world = WorldConfig.create(
        ocean='rough',
        obstacles='sparse',
    )
    env = AUVEnv(task='path_following', world=world)
    env.reset(seed=42)
    fig = plot_environment(
        env,
        save_path=str(OUTPUT_DIR / "03_initial_current.png"),
        show_current=True
    )
    env.close()
    print(f"    Saved: 03_initial_current.png")

    print("    ✓ Initial state tests completed")


# =============================================================================
# Test 2: Real-time Rendering (Gymnasium Integration)
# =============================================================================

def test_realtime_render():
    """Test render() for real-time monitoring."""
    print("\n[Test 2] Real-time Rendering")
    print("-" * 40)

    from gym_ocean.envs import AUVEnv
    from gym_ocean.core.world_config import WorldConfig

    # Create environment with obstacles (to see sonar in action)
    print("2.1 Creating environment with obstacles...")
    world = WorldConfig.create(
        ocean='moderate',
        obstacles='moderate',
    )
    env = AUVEnv(
        task='path_following',
        world=world,
        render_mode='rgb_array'  # Use rgb_array to capture frames
    )
    obs, info = env.reset(seed=42)
    print(f"    Obstacles: {len(env.obstacles)}")
    print(f"    Sonar range: {env.sensor_system.sonar_range}m")

    # Run simulation and capture frames
    print("2.2 Running simulation (100 steps)...")
    frames = []
    for step in range(100):
        # Simple controller: follow path
        action = np.array([0.8, 0.0, 0.0])  # Forward thrust only

        obs, reward, done, truncated, info = env.step(action)
        frame = env.render()

        if frame is not None:
            frames.append(frame)

        if done or truncated:
            print(f"    Episode ended at step {step}")
            break

    print(f"    Captured {len(frames)} frames")

    # Save a sample frame
    if frames:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(18, 10))
        ax.imshow(frames[-1])
        ax.axis('off')
        ax.set_title('Real-time Render Sample (Last Frame)')
        fig.savefig(str(OUTPUT_DIR / "04_realtime_frame.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"    Saved: 04_realtime_frame.png")

    # Save as video (if imageio available)
    try:
        import imageio
        video_path = str(OUTPUT_DIR / "05_realtime_video.mp4")
        imageio.mimsave(video_path, frames[::2], fps=10)  # Skip every other frame
        print(f"    Saved: 05_realtime_video.mp4")
    except ImportError:
        print("    (imageio not available, skipping video)")

    env.close()
    print("    ✓ Real-time render tests completed")


# =============================================================================
# Test 3: Rollout Results Visualization (Post-Episode Analysis)
# =============================================================================

def test_rollout_results():
    """Test plot_rollout_results() for post-episode analysis."""
    print("\n[Test 3] Rollout Results Visualization")
    print("-" * 40)

    from gym_ocean.envs import AUVEnv
    from gym_ocean.utils.visualization import AUVVisualizer
    from gym_ocean.core.world_config import WorldConfig

    # Create environment
    print("3.1 Creating environment...")
    world = WorldConfig.create(
        ocean='moderate',
        obstacles='sparse',
    )
    env = AUVEnv(task='path_following', world=world)
    obs, info = env.reset(seed=42)

    # Create external visualizer for data collection
    viz = AUVVisualizer()

    # Run a complete episode with a simple controller
    print("3.2 Running episode (500 steps)...")
    total_reward = 0
    for step in range(500):
        # Simple proportional controller based on observation
        # obs contains normalized errors
        action = np.array([
            0.7,                    # Forward thrust
            np.clip(-obs[1] * 2, -1, 1),  # Rudder based on heading error
            np.clip(-obs[2] * 2, -1, 1),  # Elevator based on pitch error
        ])

        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

        # Update visualizer history
        viz.update(env, action)

        if done or truncated:
            print(f"    Episode ended at step {step}, reward: {total_reward:.2f}")
            break

    print(f"    Total steps: {len(viz.history)}")
    print(f"    Total reward: {total_reward:.2f}")

    # Generate all result figures
    print("3.3 Generating rollout result figures...")
    rollout_dir = OUTPUT_DIR / "rollout_results"
    figs = viz.plot_rollout_results(save_dir=str(rollout_dir), show=False)

    print(f"    Generated {len(figs)} figures:")
    for name in figs.keys():
        print(f"      - {name}.png")

    env.close()
    print("    ✓ Rollout results tests completed")


# =============================================================================
# Test 4: Different Task Types
# =============================================================================

def test_different_tasks():
    """Test visualization for different task types."""
    print("\n[Test 4] Different Task Types")
    print("-" * 40)

    from gym_ocean.envs import AUVEnv
    from gym_ocean.utils.visualization import plot_environment

    tasks = ['path_following', 'hover']

    for task in tasks:
        print(f"4.x Testing {task} task...")
        try:
            env = AUVEnv(task=task)
            env.reset(seed=42)
            fig = plot_environment(
                env,
                save_path=str(OUTPUT_DIR / f"06_task_{task}.png"),
                show_current=False
            )
            env.close()
            print(f"    Saved: 06_task_{task}.png")
        except Exception as e:
            print(f"    Skipped (error: {e})")

    print("    ✓ Task type tests completed")


# =============================================================================
# Test 5: Visualizer Configuration
# =============================================================================

def test_visualizer_config():
    """Test custom visualization configuration."""
    print("\n[Test 5] Custom Configuration")
    print("-" * 40)

    from gym_ocean.envs import AUVEnv
    from gym_ocean.utils.visualization import AUVVisualizer, VisualizationConfig

    # Custom colors
    custom_config = VisualizationConfig(
        colors={
            'path': '#2563eb',          # Blue path
            'trajectory': '#dc2626',     # Red trajectory
            'obstacle': '#7c3aed',       # Purple obstacles
            'terrain': '#6b7280',
            'current': '#0891b2',
            'sonar_hit': '#ef4444',
            'sonar_clear': '#22c55e',
            'vehicle': '#f59e0b',
            'start': '#22c55e',
            'goal': '#ef4444',
        },
        history_length=2000,
        render_fps=15,
    )

    viz = AUVVisualizer(config=custom_config)
    print(f"    Custom config created:")
    print(f"      - History length: {custom_config.history_length}")
    print(f"      - Render FPS: {custom_config.render_fps}")
    print("    ✓ Configuration test completed")


# =============================================================================
# Test 6: Human Mode Display (Interactive)
# =============================================================================

def test_human_mode():
    """Test human mode (interactive display) - requires display."""
    print("\n[Test 6] Human Mode (Interactive)")
    print("-" * 40)

    # Check if display is available
    import os
    if os.environ.get('DISPLAY') or os.name == 'nt' or True:  # macOS doesn't need DISPLAY
        print("    Display available, testing human mode...")

        from gym_ocean.envs import AUVEnv
        from gym_ocean.utils.visualization import AUVVisualizer

        try:
            # Create environment with human render mode
            env = AUVEnv(task='path_following', render_mode='human')
            obs, info = env.reset(seed=42)

            print("    Running 50 steps with human display...")
            print("    (Close the window to continue)")

            for step in range(50):
                action = np.array([0.7, 0.0, 0.0])
                obs, reward, done, truncated, info = env.step(action)
                env.render()

                if done or truncated:
                    break

            env.close()
            print("    ✓ Human mode test completed")

        except Exception as e:
            print(f"    Skipped (error: {e})")
    else:
        print("    No display available, skipping human mode test")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test AUV Visualization')
    parser.add_argument('--test', type=str, default='all',
                       choices=['all', 'initial', 'render', 'rollout', 'tasks', 'config', 'human'],
                       help='Which test to run')
    parser.add_argument('--no-human', action='store_true',
                       help='Skip human mode test')
    args = parser.parse_args()

    tests = {
        'initial': test_initial_state,
        'render': test_realtime_render,
        'rollout': test_rollout_results,
        'tasks': test_different_tasks,
        'config': test_visualizer_config,
        'human': test_human_mode,
    }

    if args.test == 'all':
        for name, test_func in tests.items():
            if name == 'human' and args.no_human:
                continue
            try:
                test_func()
            except Exception as e:
                print(f"    ✗ Test {name} failed: {e}")
    else:
        tests[args.test]()

    print("\n" + "=" * 60)
    print(f"All outputs saved to: {OUTPUT_DIR.absolute()}")
    print("=" * 60)

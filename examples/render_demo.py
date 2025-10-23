"""
Rendering demonstration for gym_ocean environments.

This script demonstrates three different rendering modes:
1. Human mode - Real-time visualization window
2. RGB array mode - For video recording
3. No rendering - Fast training mode

Requirements:
    pip install gymnasium
    pip install gym-ocean
    # For video recording:
    pip install moviepy  # or opencv-python
"""

import sys
import os
import time
import numpy as np

# Setup path for development mode
# This allows the script to work both when the package is installed
# and when running directly from the repository
def setup_dev_path():
    """Add parent directory to path for development mode."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    
    # Check if we're in development mode (gym_ocean directory exists as sibling)
    if os.path.exists(os.path.join(parent_dir, '__init__.py')):
        # We're in the repo, add parent's parent to path
        repo_root = parent_dir
        projects_dir = os.path.dirname(repo_root)
        if projects_dir not in sys.path:
            sys.path.insert(0, projects_dir)
    
setup_dev_path()


def demo_human_mode():
    """
    Demo 1: Human mode with real-time visualization.
    
    This mode displays a matplotlib window that updates in real-time
    as the agent interacts with the environment.
    """
    print("=" * 70)
    print("Demo 1: Human Mode - Real-time Visualization")
    print("=" * 70)
    print("\nThis will open a visualization window showing:")
    print("  - 3D trajectory (top-left)")
    print("  - Tracking error (top-right)")
    print("  - Velocity & control (bottom-left)")
    print("  - Performance metrics (bottom-right)")
    print("\nPress Ctrl+C to stop early...")
    print()
    
    try:
        import gymnasium as gym
        # Import gym_ocean to register environments
        import gym_ocean  # noqa: F401
        
        # Create environment with human rendering
        env = gym.make(
            'OceanNavigation-v0',
            render_mode='human'
        )
        
        print("✓ Environment created with render_mode='human'")
        
        # Reset environment
        obs, info = env.reset(seed=42)
        print(f"✓ Environment reset (observation shape: {obs.shape})")
        
        # Run episode with rendering
        print("\n▶ Running episode with real-time rendering...")
        total_reward = 0
        steps = 0
        max_steps = 500
        
        start_time = time.time()
        
        for step in range(max_steps):
            # Simple policy: move forward with slight corrections
            action = np.array([
                0.6,  # Thrust (60%)
                0.1 * np.sin(step * 0.05),  # Rudder (oscillating)
                -0.05  # Elevator (slight dive)
            ], dtype=np.float32)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            
            # Render (this updates the visualization window)
            env.render()
            
            # Print progress every 50 steps
            if step % 50 == 0:
                print(f"  Step {step:3d}: Reward = {reward:6.2f}, "
                      f"Total = {total_reward:8.2f}")
            
            # Check termination
            if terminated or truncated:
                reason = "Goal reached!" if terminated else "Episode truncated"
                print(f"\n✓ Episode ended: {reason}")
                break
            
            # Small delay to see visualization (optional)
            time.sleep(0.01)
        
        elapsed = time.time() - start_time
        
        # Summary
        print(f"\n{'='*70}")
        print(f"Episode Summary:")
        print(f"  Steps:        {steps}")
        print(f"  Total Reward: {total_reward:.2f}")
        print(f"  Time:         {elapsed:.2f}s")
        print(f"  FPS:          {steps/elapsed:.1f}")
        print(f"{'='*70}\n")
        
        # Close and cleanup
        env.close()
        print("✓ Environment closed\n")
        
        return True
        
    except KeyboardInterrupt:
        print("\n\n✓ Demo interrupted by user")
        if 'env' in locals():
            env.close()
        return True
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_rgb_array_mode():
    """
    Demo 2: RGB array mode for video recording.
    
    This mode returns numpy arrays that can be used to create videos.
    """
    print("=" * 70)
    print("Demo 2: RGB Array Mode - Video Recording")
    print("=" * 70)
    print("\nThis mode returns numpy arrays suitable for video recording.")
    print("We'll collect frames and optionally save them as a video.\n")
    
    try:
        import gymnasium as gym
        # Import gym_ocean to register environments
        import gym_ocean  # noqa: F401
        
        # Create environment with rgb_array rendering
        env = gym.make(
            'OceanNavigation-v0',
            render_mode='rgb_array'
        )
        
        print("✓ Environment created with render_mode='rgb_array'")
        
        # Reset environment
        obs, info = env.reset(seed=42)
        
        # Collect frames
        frames = []
        total_reward = 0
        max_steps = 200  # Shorter for video demo
        
        print(f"\n▶ Collecting {max_steps} frames...")
        
        for step in range(max_steps):
            # Simple policy
            action = np.array([
                0.6,
                0.1 * np.sin(step * 0.05),
                -0.05
            ], dtype=np.float32)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            # Render and collect frame
            frame = env.render()  # Returns numpy array
            if frame is not None:
                frames.append(frame)
            
            if step % 50 == 0:
                print(f"  Collected {len(frames)} frames...")
            
            if terminated or truncated:
                break
        
        print(f"\n✓ Collected {len(frames)} frames")
        
        if len(frames) > 0:
            frame_shape = frames[0].shape
            print(f"  Frame shape: {frame_shape} (height, width, RGB)")
            print(f"  Total size:  {len(frames) * frames[0].nbytes / 1024 / 1024:.2f} MB")
            
            # Try to save video if moviepy is available
            try:
                from moviepy.editor import ImageSequenceClip
                
                output_dir = "./videos"
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, "auv_navigation.mp4")
                
                print(f"\n▶ Saving video to {output_path}...")
                clip = ImageSequenceClip(frames, fps=10)
                clip.write_videofile(output_path, verbose=False, logger=None)
                print(f"✓ Video saved successfully!")
                
            except ImportError:
                print("\n  Note: Install moviepy to save videos:")
                print("    pip install moviepy")
        
        env.close()
        print("\n✓ Environment closed\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_record_video_wrapper():
    """
    Demo 3: Using Gymnasium's RecordVideo wrapper.
    
    This is the recommended way to record videos in Gymnasium.
    """
    print("=" * 70)
    print("Demo 3: RecordVideo Wrapper")
    print("=" * 70)
    print("\nUsing Gymnasium's built-in RecordVideo wrapper.")
    print("Videos are automatically saved after each episode.\n")
    
    try:
        import gymnasium as gym
        from gymnasium.wrappers import RecordVideo
        # Import gym_ocean to register environments
        import gym_ocean  # noqa: F401
        
        # Create environment
        env = gym.make(
            'OceanNavigation-v0',
            render_mode='rgb_array'  # Required for video recording
        )
        
        # Wrap with RecordVideo
        output_dir = "./videos"
        os.makedirs(output_dir, exist_ok=True)
        
        env = RecordVideo(
            env,
            output_dir,
            episode_trigger=lambda x: True,  # Record every episode
            name_prefix="auv_navigation"
        )
        
        print(f"✓ Environment wrapped with RecordVideo")
        print(f"  Output directory: {output_dir}")
        
        # Run episode (video is recorded automatically)
        print("\n▶ Running episode (recording video)...")
        
        obs, info = env.reset(seed=42)
        total_reward = 0
        steps = 0
        
        for step in range(200):
            action = np.array([
                0.6,
                0.1 * np.sin(step * 0.05),
                -0.05
            ], dtype=np.float32)
            
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        print(f"\n✓ Episode completed ({steps} steps, reward: {total_reward:.2f})")
        
        # Close (triggers video save)
        env.close()
        print(f"✓ Video saved to {output_dir}")
        
        # List saved videos
        video_files = [f for f in os.listdir(output_dir) if f.endswith('.mp4')]
        if video_files:
            print(f"\nSaved videos:")
            for vf in video_files:
                file_path = os.path.join(output_dir, vf)
                file_size = os.path.getsize(file_path) / 1024 / 1024
                print(f"  - {vf} ({file_size:.2f} MB)")
        
        print()
        return True
        
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_no_rendering():
    """
    Demo 4: No rendering mode - Fast training.
    
    This is the default mode for training, with no visualization overhead.
    """
    print("=" * 70)
    print("Demo 4: No Rendering - Fast Training Mode")
    print("=" * 70)
    print("\nWithout rendering, the environment runs much faster.")
    print("This is ideal for training reinforcement learning agents.\n")
    
    try:
        import gymnasium as gym
        # Import gym_ocean to register environments
        import gym_ocean  # noqa: F401
        
        # Create environment without rendering
        env = gym.make('OceanNavigation-v0')  # No render_mode
        
        print("✓ Environment created (no rendering)")
        
        # Run multiple episodes to measure speed
        num_episodes = 5
        total_steps = 0
        total_time = 0
        
        print(f"\n▶ Running {num_episodes} episodes without rendering...")
        
        for episode in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            episode_steps = 0
            
            start_time = time.time()
            
            for step in range(200):
                action = np.array([
                    0.6,
                    0.1 * np.sin(step * 0.05),
                    -0.05
                ], dtype=np.float32)
                
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                episode_steps += 1
                
                if terminated or truncated:
                    break
            
            episode_time = time.time() - start_time
            total_steps += episode_steps
            total_time += episode_time
            
            print(f"  Episode {episode+1}: {episode_steps:3d} steps in "
                  f"{episode_time:.3f}s ({episode_steps/episode_time:.0f} FPS)")
        
        avg_fps = total_steps / total_time
        
        print(f"\n{'='*70}")
        print(f"Performance Summary:")
        print(f"  Total steps:   {total_steps}")
        print(f"  Total time:    {total_time:.2f}s")
        print(f"  Average FPS:   {avg_fps:.0f}")
        print(f"{'='*70}\n")
        
        print("Note: With rendering enabled, expect ~10-30 FPS")
        print("      Without rendering, expect >1000 FPS")
        
        env.close()
        print("\n✓ Environment closed\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all rendering demos."""
    print("\n" + "=" * 70)
    print("GYM_OCEAN RENDERING DEMONSTRATION")
    print("=" * 70)
    print("\nThis script demonstrates different rendering modes for gym_ocean.")
    print("You can run specific demos by passing their numbers as arguments:")
    print("  python render_demo.py 1    # Human mode only")
    print("  python render_demo.py 2 3  # RGB array and RecordVideo")
    print()
    
    # Check command line arguments
    if len(sys.argv) > 1:
        demo_nums = [int(x) for x in sys.argv[1:]]
    else:
        demo_nums = [1, 2, 3, 4]  # Run all by default
    
    demos = {
        1: ("Human Mode", demo_human_mode),
        2: ("RGB Array Mode", demo_rgb_array_mode),
        3: ("RecordVideo Wrapper", demo_record_video_wrapper),
        4: ("No Rendering", demo_no_rendering),
    }
    
    results = []
    
    for num in demo_nums:
        if num in demos:
            name, func = demos[num]
            try:
                passed = func()
                results.append((name, passed))
                
                # Pause between demos
                if num != demo_nums[-1]:
                    print("\nPress Enter to continue to next demo...")
                    input()
            except KeyboardInterrupt:
                print("\n\nDemo interrupted by user")
                break
        else:
            print(f"Warning: Demo {num} not found")
    
    # Summary
    if results:
        print("\n" + "=" * 70)
        print("DEMO SUMMARY")
        print("=" * 70)
        
        for name, passed in results:
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"{status}: {name}")
        
        passed_count = sum(1 for _, p in results if p)
        total_count = len(results)
        
        print(f"\nTotal: {passed_count}/{total_count} demos passed")
        
        if passed_count == total_count:
            print("\n🎉 All demos completed successfully!")
            print("\nNext steps:")
            print("  1. Use render_mode='human' during development/debugging")
            print("  2. Use RecordVideo wrapper to create demo videos")
            print("  3. Train without rendering for maximum speed")
        else:
            print(f"\n⚠️  {total_count - passed_count} demo(s) failed")
    
    print()


if __name__ == "__main__":
    main()


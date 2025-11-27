"""
Rendering demonstration for gym-ocean environments.

This script demonstrates:
1. Creating environment with different render modes
2. Using 'human' mode for real-time visualization
3. Using 'rgb_array' mode for video recording
4. Collecting frames and creating videos

Note: Run this script from outside the project directory, or ensure
gym-ocean is installed with `pip install -e .`
"""

import numpy as np


def demo_no_render():
    """Demo: Running without rendering (fastest)."""
    print("=" * 60)
    print("Demo 1: No Rendering (Fastest for Training)")
    print("=" * 60)

    try:
        import gymnasium as gym
        import gym_ocean

        # Create environment without render mode
        env = gym.make('gym_ocean/Ocean-PathFollowing-v0')

        print(f"Environment: Ocean-PathFollowing-v0")
        print(f"Render mode: None (no rendering)")

        obs, info = env.reset(seed=42)

        total_reward = 0
        for step in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"Ran {step + 1} steps, total reward: {total_reward:.2f}")
        env.close()
        return True

    except Exception as e:
        print(f"Failed: {e}")
        return False


def demo_human_render():
    """Demo: Real-time visualization with human mode."""
    print("\n" + "=" * 60)
    print("Demo 2: Human Render Mode (Real-time Display)")
    print("=" * 60)

    try:
        import gymnasium as gym
        import gym_ocean

        # Create environment with human render mode
        env = gym.make('gym_ocean/Ocean-PathFollowing-v0', render_mode='human')

        print(f"Environment: Ocean-PathFollowing-v0")
        print(f"Render mode: human")
        print("A window should open showing real-time visualization...")

        obs, info = env.reset(seed=42)

        total_reward = 0
        for step in range(50):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # Render to display
            env.render()

            if done or truncated:
                break

        print(f"Ran {step + 1} steps, total reward: {total_reward:.2f}")
        env.close()
        return True

    except Exception as e:
        print(f"Failed: {e}")
        if 'display' in str(e).lower() or 'Tk' in str(e):
            print("(This is expected on headless systems)")
        return False


def demo_rgb_array_render():
    """Demo: Collecting frames for video recording."""
    print("\n" + "=" * 60)
    print("Demo 3: RGB Array Mode (Video Recording)")
    print("=" * 60)

    try:
        import gymnasium as gym
        import gym_ocean

        # Create environment with rgb_array render mode
        env = gym.make('gym_ocean/Ocean-PathFollowing-v0', render_mode='rgb_array')

        print(f"Environment: Ocean-PathFollowing-v0")
        print(f"Render mode: rgb_array")

        obs, info = env.reset(seed=42)

        frames = []
        total_reward = 0

        for step in range(30):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # Get frame as numpy array
            frame = env.render()
            if frame is not None:
                frames.append(frame)

            if done or truncated:
                break

        print(f"Ran {step + 1} steps, total reward: {total_reward:.2f}")
        print(f"Collected {len(frames)} frames")

        if frames:
            print(f"Frame shape: {frames[0].shape}")
            print(f"Frame dtype: {frames[0].dtype}")

        env.close()
        return True, frames

    except Exception as e:
        print(f"Failed: {e}")
        return False, []


def demo_save_video(frames, filename='auv_demo.mp4'):
    """Demo: Save collected frames as video."""
    print("\n" + "=" * 60)
    print("Demo 4: Saving Video")
    print("=" * 60)

    if not frames:
        print("No frames to save")
        return False

    try:
        import imageio

        print(f"Saving {len(frames)} frames to {filename}...")
        imageio.mimsave(filename, frames, fps=10)
        print(f"Video saved successfully!")
        return True

    except ImportError:
        print("imageio not installed. Install with: pip install imageio[ffmpeg]")
        return False
    except Exception as e:
        print(f"Failed to save video: {e}")
        return False


def demo_gymnasium_wrappers():
    """Demo: Using Gymnasium's built-in video recording wrapper."""
    print("\n" + "=" * 60)
    print("Demo 5: Gymnasium RecordVideo Wrapper")
    print("=" * 60)

    try:
        import gymnasium as gym
        from gymnasium.wrappers import RecordVideo
        import gym_ocean

        # Create environment with rgb_array mode
        env = gym.make('gym_ocean/Ocean-PathFollowing-v0', render_mode='rgb_array')

        # Wrap with RecordVideo
        env = RecordVideo(
            env,
            video_folder='./videos',
            episode_trigger=lambda x: True,  # Record every episode
            name_prefix='auv_episode'
        )

        print("Recording video using Gymnasium's RecordVideo wrapper...")

        obs, info = env.reset(seed=42)

        for step in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)

            if done or truncated:
                break

        print(f"Ran {step + 1} steps")
        print("Video saved to ./videos/")

        env.close()
        return True

    except Exception as e:
        print(f"Failed: {e}")
        return False


def main():
    """Run all rendering demos."""
    print("\n" + "=" * 60)
    print("Gym-Ocean Rendering Demo")
    print("=" * 60)

    # Demo 1: No rendering
    demo_no_render()

    # Demo 2: Human mode (may fail on headless systems)
    demo_human_render()

    # Demo 3: RGB array mode
    success, frames = demo_rgb_array_render()

    # Demo 4: Save video (if frames collected)
    if success and frames:
        demo_save_video(frames)

    # Demo 5: Gymnasium wrappers
    demo_gymnasium_wrappers()

    print("\n" + "=" * 60)
    print("Rendering Demo Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()

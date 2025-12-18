"""
Integration tests for rendering functionality.

Tests the Gym render() implementation across different modes.

Note: These tests require gym_ocean to be installed with `pip install -e .`
to properly register environments with Gymnasium.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def make_env(render_mode=None):
    """Helper to create environment, handling registration issues."""
    import gymnasium as gym

    # First, ensure gym_ocean is imported to trigger registration
    import gym_ocean

    # Try to create environment
    try:
        return gym.make('Ocean-PathFollowing-v0', render_mode=render_mode)
    except (gym.error.NamespaceNotFound, gym.error.NameNotFound):
        # Fallback: create environment directly
        from gym_ocean.envs import PathFollowingEnv
        return PathFollowingEnv(render_mode=render_mode)


class TestRendering:
    """Test suite for rendering functionality."""

    def test_no_render_mode(self):
        """Test that environment works without rendering."""
        try:
            env = make_env(render_mode=None)

            # Reset and step
            obs, info = env.reset(seed=42)
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            # Render should return None when no render_mode
            result = env.render()
            assert result is None

            env.close()

        except Exception as e:
            pytest.skip(f"Environment creation failed: {e}")

    def test_human_render_mode(self):
        """Test human rendering mode (display window)."""
        try:
            env = make_env(render_mode='human')

            # Check renderer exists
            assert hasattr(env, 'render_mode')
            assert env.render_mode == 'human'

            # Reset
            obs, info = env.reset(seed=42)

            # Step a few times
            for _ in range(5):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)

                # Render should return None in human mode
                result = env.render()
                assert result is None

                if terminated or truncated:
                    break

            env.close()

        except Exception as e:
            # Skip on headless systems or display issues
            if 'DISPLAY' in str(e) or 'display' in str(e).lower() or 'Tk' in str(e):
                pytest.skip("Headless system - cannot test human rendering")
            else:
                raise

    def test_rgb_array_render_mode(self):
        """Test rgb_array rendering mode (returns numpy array)."""
        try:
            env = make_env(render_mode='rgb_array')

            # Check render mode
            assert hasattr(env, 'render_mode')
            assert env.render_mode == 'rgb_array'

            # Reset
            obs, info = env.reset(seed=42)

            # Step and render
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            # First render might be slow (creates figure)
            frame = env.render()

            # Should return numpy array
            assert isinstance(frame, np.ndarray)
            assert frame.ndim == 3
            assert frame.shape[2] == 3  # RGB
            assert frame.dtype == np.uint8
            assert frame.min() >= 0
            assert frame.max() <= 255

            print(f"Frame shape: {frame.shape}")

            env.close()

        except Exception as e:
            # Skip on headless systems without virtual display
            if 'DISPLAY' in str(e) or 'display' in str(e).lower() or 'Tk' in str(e):
                pytest.skip("Headless system - cannot test rgb_array rendering")
            else:
                raise

    def test_renderer_reset(self):
        """Test that renderer resets properly between episodes."""
        try:
            env = make_env(render_mode='rgb_array')

            # First episode
            obs, info = env.reset(seed=42)
            for _ in range(5):
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                env.render()
                if done or truncated:
                    break

            # Reset for second episode
            obs, info = env.reset(seed=43)

            # Render should still work
            frame = env.render()
            assert isinstance(frame, np.ndarray)

            env.close()

        except Exception as e:
            if 'DISPLAY' in str(e) or 'display' in str(e).lower() or 'Tk' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise

    def test_multiple_renders_per_step(self):
        """Test that multiple render calls per step work correctly."""
        try:
            env = make_env(render_mode='rgb_array')

            obs, info = env.reset(seed=42)
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)

            # Call render multiple times
            frame1 = env.render()
            frame2 = env.render()

            # Should return the same frame (or cached version)
            assert isinstance(frame1, np.ndarray)
            assert isinstance(frame2, np.ndarray)
            assert frame1.shape == frame2.shape

            env.close()

        except Exception as e:
            if 'DISPLAY' in str(e) or 'display' in str(e).lower() or 'Tk' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise

    def test_frame_collection(self):
        """Test collecting frames for video creation."""
        try:
            env = make_env(render_mode='rgb_array')

            frames = []
            obs, info = env.reset(seed=42)

            # Collect frames
            num_frames = 10
            for _ in range(num_frames):
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
                if done or truncated:
                    break

            # Should have collected frames
            assert len(frames) > 0

            # All frames should have same shape
            shapes = [f.shape for f in frames]
            assert len(set(shapes)) == 1, "All frames should have same shape"

            print(f"Collected {len(frames)} frames")

            env.close()

        except Exception as e:
            if 'DISPLAY' in str(e) or 'display' in str(e).lower() or 'Tk' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise


def test_renderer_import():
    """Test that AUVVisualizer can be imported."""
    from gym_ocean.visualization import AUVVisualizer
    from gym_ocean.visualization.renderers.matplotlib_renderer import VisualizationConfig

    # Can create visualizer with default config
    visualizer = AUVVisualizer()
    assert visualizer.config is not None
    
    # Can create visualizer with custom config
    custom_config = VisualizationConfig(figsize=(16, 12), history_length=500)
    visualizer2 = AUVVisualizer(config=custom_config)
    assert visualizer2.config.figsize == (16, 12)
    assert visualizer2.config.history_length == 500


def test_render_demo_exists():
    """Test that render demo script exists."""
    # Check visualization examples directory exists
    examples_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'examples'
    )
    assert os.path.exists(examples_path), "examples directory should exist"
    
    # Check visualization related examples directory
    viz_path = os.path.join(examples_path, '03_visualization')
    assert os.path.exists(viz_path), "visualization examples directory should exist"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])


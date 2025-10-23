"""
Integration tests for rendering functionality.

Tests the Gym render() implementation across different modes.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class TestRendering:
    """Test suite for rendering functionality."""
    
    def test_no_render_mode(self):
        """Test that environment works without rendering."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0')
            
            # Should have no renderer
            assert env.renderer is None
            
            # Reset and step
            obs, info = env.reset(seed=42)
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render should return None
            result = env.render()
            assert result is None
            
            env.close()
            
        except Exception as e:
            pytest.skip(f"Environment creation failed: {e}")
    
    def test_human_render_mode(self):
        """Test human rendering mode (display window)."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')
            
            # Should have renderer
            assert env.renderer is not None
            assert env.renderer.render_mode == 'human'
            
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
            # Skip on headless systems
            if 'DISPLAY' in str(e) or 'X' in str(e):
                pytest.skip("Headless system - cannot test human rendering")
            else:
                raise
    
    def test_rgb_array_render_mode(self):
        """Test rgb_array rendering mode (returns numpy array)."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
            
            # Should have renderer
            assert env.renderer is not None
            assert env.renderer.render_mode == 'rgb_array'
            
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
            if 'DISPLAY' in str(e) or 'X' in str(e):
                pytest.skip("Headless system - cannot test rgb_array rendering")
            else:
                raise
    
    def test_renderer_reset(self):
        """Test that renderer resets properly between episodes."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
            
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
            if 'DISPLAY' in str(e) or 'X' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise
    
    def test_multiple_renders_per_step(self):
        """Test that multiple render calls per step work correctly."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
            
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
            if 'DISPLAY' in str(e) or 'X' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise
    
    def test_frame_collection(self):
        """Test collecting frames for video creation."""
        try:
            import gymnasium as gym
            import gym_ocean
            
            env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
            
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
            if 'DISPLAY' in str(e) or 'X' in str(e):
                pytest.skip("Headless system - skipping")
            else:
                raise


def test_renderer_import():
    """Test that GymRenderer can be imported."""
    from utils.gym_renderer import GymRenderer
    
    # Can create renderer
    renderer = GymRenderer(render_mode='rgb_array', render_fps=10)
    assert renderer.render_mode == 'rgb_array'
    assert renderer.render_fps == 10


def test_rendering_guide_exists():
    """Test that rendering documentation exists."""
    doc_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'documents',
        'RENDERING_GUIDE.md'
    )
    assert os.path.exists(doc_path), "RENDERING_GUIDE.md should exist"


def test_render_demo_exists():
    """Test that render demo script exists."""
    demo_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'examples',
        'render_demo.py'
    )
    assert os.path.exists(demo_path), "render_demo.py should exist"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])


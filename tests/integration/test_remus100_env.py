"""
Integration test for Remus100 in PathFollowingEnv.

Validates that the Remus100 model works correctly in the complete gym_ocean environment.
"""

import numpy as np
import pytest

from gym_ocean.envs import PathFollowingEnv, HoverEnv
from gym_ocean.config import EnvironsConfig, Config


class TestRemus100Integration:
    """Integration tests for AUV in PathFollowingEnv."""

    def test_env_creation(self):
        """Test environment creation with default vehicle."""
        env = PathFollowingEnv()

        assert env is not None
        assert env.vehicle is not None
        assert hasattr(env.vehicle, 'dynamics')
        assert hasattr(env.vehicle, 'mass')
        assert hasattr(env.vehicle, 'length')
        env.close()
        
    def test_env_reset(self):
        """Test environment reset."""
        env = PathFollowingEnv()
        obs, info = env.reset()
        
        assert obs is not None
        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)
        env.close()
        
    def test_env_step_calm_water(self):
        """Test stepping in calm water."""
        config = Config(env=EnvironsConfig.create(current='calm'))
        env = PathFollowingEnv(env_config=config)
        
        obs, info = env.reset()
        action = np.array([0.5, 0.0, 0.0])  # Forward thrust
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert terminated in (True, False)
        assert truncated in (True, False)
        assert isinstance(info, dict)
        env.close()
        
    def test_env_step_with_current(self):
        """Test stepping with ocean current."""
        config = Config(env=EnvironsConfig.create(current='moderate'))
        env = PathFollowingEnv(env_config=config)
        
        obs, info = env.reset()
        action = np.array([0.5, 0.0, 0.0])
        
        # Run for multiple steps
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
                
            # State should remain valid
            assert np.isfinite(obs).all()
        env.close()
            
    def test_episode_completion(self):
        """Test completing an episode."""
        config = Config(env=EnvironsConfig.create(current='calm'))
        env = HoverEnv(env_config=config)
        
        obs, info = env.reset()
        
        total_reward = 0
        steps = 0
        max_steps = 100
        
        for _ in range(max_steps):
            action = np.array([0.3, 0.0, 0.0])  # Light thrust
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        assert steps > 0
        assert steps <= max_steps
        env.close()
        
    def test_control_authority(self):
        """Test that vehicle responds to controls."""
        config = Config(env=EnvironsConfig.create(current='calm'))
        env = PathFollowingEnv(env_config=config)
        
        obs, info = env.reset()
        
        # Apply thrust
        thrust_action = np.array([0.8, 0.0, 0.0])
        for _ in range(20):
            obs, _, _, _, _ = env.step(thrust_action)
        
        # Should have forward velocity
        u = env.vehicle._state[6]
        assert u > 0.1, f"Should have forward velocity, got u={u}"
        
        # Apply rudder
        rudder_action = np.array([0.8, 1.0, 0.0])
        for _ in range(50):
            obs, _, _, _, _ = env.step(rudder_action)
        
        # Should have yaw rate
        r = env.vehicle._state[11]
        assert abs(r) > 0.0001, f"Should have yaw rate, got r={r}"
        env.close()
        
    def test_energy_tracking_in_env(self):
        """Test energy tracking through environment."""
        config = Config(env=EnvironsConfig.create(current='calm'))
        env = PathFollowingEnv(env_config=config)

        obs, info = env.reset()
        action = np.array([0.7, 0.1, 0.1])

        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(action)

        # Energy should be tracked
        energy_stats = env.vehicle.get_energy_stats()
        assert energy_stats['total_energy'] > 0
        assert energy_stats['average_power'] > 0
        env.close()
        
    def test_numerical_stability_long_episode(self):
        """Test numerical stability over long episode."""
        config = Config(env=EnvironsConfig.create(current='moderate'))
        env = PathFollowingEnv(env_config=config)
        
        obs, info = env.reset()
        action = np.array([0.6, 0.1, 0.05])
        
        for step in range(500):  # 50 seconds
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Check for numerical issues
            assert np.isfinite(obs).all(), f"Invalid observation at step {step}"
            assert np.isfinite(reward), f"Invalid reward at step {step}"
            
            if terminated or truncated:
                break
        
        # Should complete without errors
        assert step >= 0
        env.close()
        
    def test_different_tasks(self):
        """Test Remus100 works with different tasks."""
        from gym_ocean.envs import DockingEnv
        
        env_classes = [
            PathFollowingEnv,
            HoverEnv,
            DockingEnv,
        ]
        
        for env_cls in env_classes:
            config = Config(env=EnvironsConfig.create(current='calm'))
            env = env_cls(env_config=config)
            
            obs, info = env.reset()
            action = np.array([0.5, 0.0, 0.0])
            
            # Take a few steps
            for _ in range(5):
                obs, reward, terminated, truncated, info = env.step(action)
                assert np.isfinite(obs).all(), f"Task {env_cls.__name__} failed"
                
                if terminated or truncated:
                    break
            env.close()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


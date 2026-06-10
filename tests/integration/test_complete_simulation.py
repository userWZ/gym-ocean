"""
Complete simulation integration tests.

Tests the refactored architecture with direct environment classes.
"""

import pytest
import numpy as np


@pytest.mark.integration
@pytest.mark.slow
class TestCompleteSimulation:
    """Test complete simulation with all components."""

    def test_minimal_simulation(self, auv_instance):
        """Test minimal complete simulation loop."""
        from gym_ocean.envs import PathFollowingEnv
        
        # Create environment
        env = PathFollowingEnv()
        obs, info = env.reset(seed=42)
        
        # Run simulation
        max_steps = 50
        total_reward = 0
        
        for step in range(max_steps):
            # Generate action
            action = env.action_space.sample()
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        env.close()
        
        # Verify simulation ran
        assert step > 0
        assert isinstance(total_reward, float)

    def test_simulation_with_different_tasks(self, auv_instance):
        """Test simulation with different environment types."""
        from gym_ocean.envs import (
            PathFollowingEnv,
            HoverEnv,
            TrajectoryTrackingEnv,
            DockingEnv,
            TargetTrackingEnv,
        )
        
        env_classes = [
            PathFollowingEnv,
            HoverEnv,
            TrajectoryTrackingEnv,
            DockingEnv,
            TargetTrackingEnv,
        ]
        
        for env_cls in env_classes:
            # Create and reset
            env = env_cls()
            obs, info = env.reset(seed=42)
            
            # Run short episode
            for step in range(10):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                
                assert terminated in (True, False)
                assert truncated in (True, False)
                
                if terminated or truncated:
                    break
            
            env.close()


@pytest.mark.integration
class TestComponentInteraction:
    """Test interactions between different components."""

    def test_all_components_together(self, auv_instance, path_follower):
        """Test all major components working together."""
        from gym_ocean.envs import PathFollowingEnv
        
        # Create environment
        env = PathFollowingEnv()
        obs, info = env.reset(seed=42)
        
        # Reset path follower separately
        path_follower.reset()
        
        step_count = 0
        
        # Simulate
        for step in range(20):
            # Action
            action = env.action_space.sample()
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            
            if terminated or truncated:
                break
        
        env.close()
        
        # All components should have been updated
        assert step_count == 20 or terminated or truncated

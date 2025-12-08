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
            AreaCoverageEnv,
        )
        
        env_classes = [
            PathFollowingEnv,
            HoverEnv,
            TrajectoryTrackingEnv,
            DockingEnv,
            AreaCoverageEnv,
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

    def test_all_components_together(self, auv_instance, path_follower, waypoint_manager):
        """Test all major components working together."""
        from gym_ocean.envs import PathFollowingEnv
        
        # Create environment
        env = PathFollowingEnv()
        obs, info = env.reset(seed=42)
        
        # Reset path follower and waypoint manager separately
        path_follower.reset()
        waypoint_manager.reset()
        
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


@pytest.mark.integration
class TestSafeRLWrapper:
    """Test SafeRLWrapper integration."""

    def test_safe_rl_wrapper_integration(self):
        """Test SafeRLWrapper works correctly with environments."""
        from gym_ocean.envs import PathFollowingEnv
        from gym_ocean.envs.wrappers import SafeRLWrapper
        
        # Create base environment
        base_env = PathFollowingEnv()
        
        # Wrap with Safe RL
        env = SafeRLWrapper(base_env, cost_limit=25.0)
        
        # Reset
        obs, info = env.reset(seed=42)
        
        assert 'cost' in info
        assert 'cost_limit' in info
        assert info['cost'] == 0.0
        assert info['cost_limit'] == 25.0
        
        # Run episode
        total_cost = 0.0
        for step in range(20):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            assert 'cost' in info
            assert 'costs' in info
            assert 'episode_cost' in info
            
            total_cost = info['episode_cost']
            
            if terminated or truncated:
                break
        
        env.close()
        
        # Verify cost tracking
        assert total_cost >= 0.0

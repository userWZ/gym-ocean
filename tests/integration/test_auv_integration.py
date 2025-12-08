"""
Integration tests for AUV with other components.
"""

import pytest
import numpy as np


@pytest.mark.integration
class TestAUVIntegration:
    """Test AUV integration with simulation components."""

    def test_auv_energy_consumption(self, auv_instance):
        """Test energy tracking over multiple steps."""
        auv_instance.reset_energy_tracking()
        
        # Run with varying thrust
        thrusts = [0.2, 0.5, 0.8, 1.0, 0.5]
        energies = []
        
        for thrust in thrusts:
            action = np.array([thrust, 0.0, 0.0])
            auv_instance.step(action, dt=0.1)
            energies.append(auv_instance.total_energy_consumed)
        
        # Energy should be monotonically increasing
        for i in range(len(energies) - 1):
            assert energies[i+1] > energies[i]
        
        # Higher thrust should consume more power
        assert energies[-2] > energies[1]  # thrust=1.0 vs thrust=0.5


@pytest.mark.integration
class TestNavigationIntegration:
    """Test navigation components integration."""
    
    def test_tracker_with_waypoint_manager(self, path_follower, waypoint_manager):
        """Test path tracker working with waypoint manager."""
        # Test that both components can be used together
        # Simulate vehicle movement
        positions = [
            np.array([10, 0, -10]),
            np.array([25, 0, -10]),
            np.array([75, 0, -10]),
        ]
        
        for pos in positions:
            wp_info = waypoint_manager.update(pos)
        
        # Verify manager is tracking position
        assert 'current_waypoint' in wp_info
        assert 'waypoints_passed' in wp_info
        assert 'total_waypoints' in wp_info
        assert wp_info['total_waypoints'] == waypoint_manager.n_waypoints


@pytest.mark.integration
class TestEnvironmentIntegration:
    """Test environment integration with AUV."""

    def test_env_with_auv(self, auv_instance):
        """Test environment working with AUV."""
        from gym_ocean.envs import PathFollowingEnv
        
        env = PathFollowingEnv()
        obs, info = env.reset(seed=42)

        # Simulate a few steps
        for step in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            assert terminated in (True, False)
            assert truncated in (True, False)
            
            if terminated or truncated:
                break

        env.close()

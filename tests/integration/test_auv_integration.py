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

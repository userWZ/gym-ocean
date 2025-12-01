"""
Unit tests for AUV components.
"""

import pytest
import numpy as np


class TestRemus100ConfigLegacy:
    """Test Remus100 configuration (legacy tests)."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        from gym_ocean.vehicles import Remus100Config
        
        config = Remus100Config()
        
        # Remus100 uses computed mass
        assert 30.0 < config.mass < 35.0
        assert config.step_size == 0.1
        assert isinstance(config.initial_position, np.ndarray)
        assert len(config.initial_position) == 3
    
    def test_custom_config(self):
        """Test custom configuration."""
        from gym_ocean.vehicles import Remus100Config
        
        config = Remus100Config(
            step_size=0.2,
            max_rpm=2000.0,
        )
        
        # Mass is computed, not set
        assert 30.0 < config.mass < 35.0
        assert config.step_size == 0.2
        assert config.max_rpm == 2000.0
    
    def test_config_to_dict(self):
        """Test configuration to dictionary conversion."""
        from gym_ocean.vehicles import Remus100Config
        
        config = Remus100Config()
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert 'mass' in config_dict
        assert 'step_size' in config_dict


class TestAUVKinematics:
    """Test AUV kinematics."""
    
    def test_euler_to_rotation_matrix(self):
        """Test Euler angle to rotation matrix conversion."""
        from gym_ocean.utils import geomutils
        
        # Test identity (zero angles)
        R = geomutils.Rzyx(0, 0, 0)
        np.testing.assert_array_almost_equal(R, np.eye(3))
        
        # Test 90 degree yaw
        R = geomutils.Rzyx(0, 0, np.pi/2)
        expected = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])
        np.testing.assert_array_almost_equal(R, expected, decimal=6)
    
    def test_body_to_world_velocity(self):
        """Test velocity transformation."""
        from gym_ocean.utils import geomutils
        
        body_vel = np.array([1, 0, 0])
        
        # No rotation
        world_vel = geomutils.body_to_world_velocity(body_vel, 0, 0, 0)
        np.testing.assert_array_almost_equal(world_vel, body_vel)
        
        # 90 degree yaw
        world_vel = geomutils.body_to_world_velocity(body_vel, 0, 0, np.pi/2)
        expected = np.array([0, 1, 0])
        np.testing.assert_array_almost_equal(world_vel, expected, decimal=6)
    
    def test_smallest_signed_angle(self):
        """Test angle wrapping."""
        from gym_ocean.utils import geomutils
        
        # Test wrapping
        assert abs(geomutils.ssa(0)) < 1e-10
        assert abs(geomutils.ssa(np.pi)) - np.pi < 1e-10
        assert abs(geomutils.ssa(-np.pi)) - np.pi < 1e-10
        assert abs(geomutils.ssa(2*np.pi)) < 1e-10
        assert abs(geomutils.ssa(3*np.pi)) - np.pi < 1e-10


class TestRemus100Integration:
    """Test complete Remus100 integration (legacy tests)."""
    
    def test_creation(self, auv_config):
        """Test Remus100 creation."""
        from gym_ocean.vehicles import Remus100
        
        auv = Remus100(auv_config)
        
        assert auv is not None
        assert auv.remus_config == auv_config
    
    def test_reset(self, auv_instance):
        """Test AUV reset."""
        state = auv_instance.reset()
        
        assert state.shape == (12,)
        np.testing.assert_array_almost_equal(auv_instance.position, np.zeros(3))
        np.testing.assert_array_almost_equal(auv_instance.attitude, np.zeros(3))
    
    def test_step(self, auv_instance):
        """Test AUV step function."""
        initial_state = auv_instance.state.copy()
        
        action = np.array([0.5, 0.1, -0.05])
        new_state = auv_instance.step(action, dt=0.1)
        
        assert new_state.shape == (12,)
        # State should have changed
        assert not np.allclose(new_state, initial_state)
    
    def test_properties(self, auv_instance):
        """Test AUV properties."""
        # Test all properties return correct shapes
        assert auv_instance.position.shape == (3,)
        assert auv_instance.velocity.shape == (3,)
        assert auv_instance.attitude.shape == (3,)
        assert auv_instance.angular_velocity.shape == (3,)
        assert auv_instance.relative_velocity.shape == (3,)
        
        # Test scalar properties
        assert isinstance(auv_instance.chi, (float, np.floating))
        assert isinstance(auv_instance.upsilon, (float, np.floating))
        assert isinstance(auv_instance.roll, (float, np.floating))
        assert isinstance(auv_instance.pitch, (float, np.floating))
        assert isinstance(auv_instance.yaw, (float, np.floating))
    
    def test_energy_tracking(self, auv_instance):
        """Test energy consumption tracking."""
        auv_instance.reset_energy_tracking()
        
        # Run for a few steps
        for _ in range(10):
            action = np.array([0.5, 0.1, 0.0])
            auv_instance.step(action, dt=0.1)
        
        assert auv_instance.power_consumption > 0
        assert auv_instance.total_energy_consumed > 0
        
        # Energy should accumulate
        initial_energy = auv_instance.total_energy_consumed
        auv_instance.step(action, dt=0.1)
        assert auv_instance.total_energy_consumed > initial_energy


# ============================================================================
# Pytest Marks
# ============================================================================

pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.slow = pytest.mark.slow


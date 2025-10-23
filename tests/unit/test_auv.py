"""
Unit tests for AUV components.
"""

import pytest
import numpy as np


class TestAUVConfig:
    """Test AUV configuration."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        from gym_ocean.vehicles.auv import AUVConfig
        
        config = AUVConfig()
        
        assert config.mass == 30.5
        assert config.step_size == 0.1
        assert config.max_thrust == 100.0
        assert isinstance(config.initial_position, np.ndarray)
        assert len(config.initial_position) == 3
    
    def test_custom_config(self):
        """Test custom configuration."""
        from gym_ocean.vehicles.auv import AUVConfig
        
        config = AUVConfig(
            mass=50.0,
            step_size=0.2,
            max_thrust=150.0,
        )
        
        assert config.mass == 50.0
        assert config.step_size == 0.2
        assert config.max_thrust == 150.0
    
    def test_config_to_dict(self):
        """Test configuration to dictionary conversion."""
        from gym_ocean.vehicles.auv import AUVConfig
        
        config = AUVConfig()
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert 'mass' in config_dict
        assert 'step_size' in config_dict


class TestAUVKinematics:
    """Test AUV kinematics."""
    
    def test_euler_to_rotation_matrix(self):
        """Test Euler angle to rotation matrix conversion."""
        from gym_ocean.vehicles.auv.auv_kinematics import AUVKinematics
        
        # Test identity (zero angles)
        R = AUVKinematics.euler_to_rotation_matrix(0, 0, 0)
        np.testing.assert_array_almost_equal(R, np.eye(3))
        
        # Test 90 degree yaw
        R = AUVKinematics.euler_to_rotation_matrix(0, 0, np.pi/2)
        expected = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])
        np.testing.assert_array_almost_equal(R, expected, decimal=6)
    
    def test_body_to_world_velocity(self):
        """Test velocity transformation."""
        from gym_ocean.vehicles.auv.auv_kinematics import AUVKinematics
        
        body_vel = np.array([1, 0, 0])
        
        # No rotation
        world_vel = AUVKinematics.body_to_world_velocity(body_vel, 0, 0, 0)
        np.testing.assert_array_almost_equal(world_vel, body_vel)
        
        # 90 degree yaw
        world_vel = AUVKinematics.body_to_world_velocity(body_vel, 0, 0, np.pi/2)
        expected = np.array([0, 1, 0])
        np.testing.assert_array_almost_equal(world_vel, expected, decimal=6)
    
    def test_smallest_signed_angle(self):
        """Test angle wrapping."""
        from gym_ocean.vehicles.auv.auv_kinematics import AUVKinematics
        
        # Test wrapping
        assert abs(AUVKinematics.smallest_signed_angle(0)) < 1e-10
        assert abs(AUVKinematics.smallest_signed_angle(np.pi)) - np.pi < 1e-10
        assert abs(AUVKinematics.smallest_signed_angle(-np.pi)) - np.pi < 1e-10
        assert abs(AUVKinematics.smallest_signed_angle(2*np.pi)) < 1e-10
        assert abs(AUVKinematics.smallest_signed_angle(3*np.pi)) - np.pi < 1e-10


class TestAUVDynamics:
    """Test AUV dynamics."""
    
    def test_mass_matrix(self, auv_config):
        """Test mass matrix computation."""
        from gym_ocean.vehicles.auv.auv_dynamics import AUVDynamics
        
        dynamics = AUVDynamics(auv_config)
        M = dynamics.mass_matrix
        
        assert M.shape == (6, 6)
        assert np.all(np.diag(M) > 0)  # All diagonal elements positive
        assert np.allclose(M, M.T)  # Should be symmetric (for this simple model)
    
    def test_damping_matrix(self, auv_config):
        """Test damping matrix computation."""
        from gym_ocean.vehicles.auv.auv_dynamics import AUVDynamics
        
        dynamics = AUVDynamics(auv_config)
        velocity = np.array([1, 0, 0, 0, 0, 0])
        D = dynamics.compute_damping_matrix(velocity)
        
        assert D.shape == (6, 6)
        # Damping matrix diagonal should be non-zero (damping coefficients)
        assert np.all(np.abs(np.diag(D)) > 0)
    
    def test_restoring_forces(self, auv_config):
        """Test gravitational/buoyancy forces."""
        from gym_ocean.vehicles.auv.auv_dynamics import AUVDynamics
        
        dynamics = AUVDynamics(auv_config)
        
        # Test level attitude (no restoring forces)
        attitude = np.array([0, 0, 0])
        g = dynamics.compute_restoring_forces(attitude)
        
        assert g.shape == (6,)
        # Should have some force due to W-B difference
        assert abs(g[2]) > 0  # Vertical force


class TestAUVActuators:
    """Test AUV actuator system."""
    
    def test_initialization(self, auv_config):
        """Test actuator initialization."""
        from gym_ocean.vehicles.auv.auv_actuators import AUVActuators
        
        actuators = AUVActuators(auv_config)
        
        assert actuators.thrust == 0.0
        assert actuators.rudder == 0.0
        assert actuators.elevator == 0.0
        assert actuators.current_power == 0.0
    
    def test_set_controls(self, auv_config):
        """Test control setting with saturation."""
        from gym_ocean.vehicles.auv.auv_actuators import AUVActuators
        
        actuators = AUVActuators(auv_config)
        
        # Normal input
        action = np.array([0.5, 0.2, -0.1])
        thrust, rudder, elevator = actuators.set_controls(action)
        
        assert 0 <= thrust <= auv_config.max_thrust
        assert abs(rudder) <= auv_config.max_rudder
        assert abs(elevator) <= auv_config.max_elevator
        
        # Saturated input
        action = np.array([2.0, 5.0, -5.0])
        thrust, rudder, elevator = actuators.set_controls(action)
        
        assert thrust == auv_config.max_thrust
        assert rudder == auv_config.max_rudder
        assert elevator == -auv_config.max_elevator
    
    def test_power_consumption(self, auv_config):
        """Test power consumption calculation."""
        from gym_ocean.vehicles.auv.auv_actuators import AUVActuators
        
        actuators = AUVActuators(auv_config)
        
        # Set some controls
        action = np.array([0.5, 0.1, -0.05])
        actuators.set_controls(action)
        
        # Compute power
        power, energy = actuators.compute_power_consumption(dt=0.1)
        
        assert power > 0  # Should consume power
        assert energy > 0  # Should consume energy
        assert actuators.total_energy == energy


class TestAUVIntegration:
    """Test complete AUV integration."""
    
    def test_creation(self, auv_config):
        """Test AUV creation."""
        from gym_ocean.vehicles.auv import AUV
        
        auv = AUV(auv_config)
        
        assert auv is not None
        assert auv.auv_config == auv_config
    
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


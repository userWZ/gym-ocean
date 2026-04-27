"""
Unit tests for NTNU AUV model.

Verifies the implementation against gym_auv's behavior.
"""

import pytest
import numpy as np

from gym_ocean.vehicles.ntnu import NTNU, NTNUConfig


def test_ntnu_initialization():
    """Test NTNU initialization."""
    auv = NTNU()
    
    assert auv.state.shape == (12,)
    assert auv.position.shape == (3,)
    assert auv.attitude.shape == (3,)
    assert auv.velocity.shape == (3,)  # NED 世界系 3D 绝对速度
    assert auv.mass > 0
    assert auv.length > 0


def test_ntnu_reset():
    """Test reset functionality."""
    auv = NTNU()

    # Reset with default
    state1 = auv.reset()
    assert np.allclose(state1, np.zeros(12))

    # Reset with custom state (12D: position + attitude + velocities)
    custom_state = np.array([10, 20, -5, 0.1, 0.2, 0.3, 0, 0, 0, 0, 0, 0])
    state2 = auv.reset(custom_state)
    assert np.allclose(state2[:6], custom_state[:6])


def test_ntnu_reset_rejects_non_1d_state():
    """NTNU state 必须保持严格 1D，避免数组维度污染到环境 tracker。"""
    auv = NTNU()

    with pytest.raises(ValueError, match="shape"):
        auv.reset(np.zeros((12, 1)))


def test_ntnu_step():
    """Test simulation step."""
    auv = NTNU()
    auv.reset()
    
    action = np.array([0.5, 0.1, -0.1])
    state = auv.step(action, dt=0.1)
    
    # State should change
    assert not np.allclose(state, np.zeros(12))
    
    # Position should change (vehicle is moving)
    assert np.linalg.norm(auv.velocity) > 0


def test_ntnu_actuators():
    """Test actuator commands."""
    auv = NTNU()
    auv.reset()
    
    # Apply maximum thrust, no rudder/elevator
    action = np.array([1.0, 0.0, 0.0])
    auv.step(action, dt=0.1)
    
    # Thrust should be at maximum
    assert auv.thrust > 0
    assert auv.thrust <= auv.config.thrust_max
    
    # Rudder and elevator should be small (due to low-pass filter)
    assert abs(auv.rudder_angle) < 0.1
    assert abs(auv.elevator_angle) < 0.1


def test_ntnu_energy_tracking():
    """Test energy consumption tracking."""
    auv = NTNU()
    auv.reset()
    
    # Initial energy should be zero
    assert auv.total_energy_consumed == 0.0
    
    # Run some steps
    action = np.array([0.8, 0.2, 0.1])
    for _ in range(10):
        auv.step(action, dt=0.1)
    
    # Energy should increase
    assert auv.total_energy_consumed > 0
    assert auv.power_consumption > 0
    
    # Reset energy tracking
    auv.reset_energy_tracking()
    assert auv.total_energy_consumed == 0.0


def test_ntnu_angles():
    """Test angle wrapping and properties."""
    auv = NTNU()

    # Set attitude with angles > π (12D state)
    init_state = np.array([0, 0, 0, 3.5, 2.8, -4.0, 0, 0, 0, 0, 0, 0])
    auv.reset(init_state)

    # Take a step to trigger angle wrapping
    auv.step(np.array([0.1, 0, 0]), dt=0.1)

    # Angles should be wrapped to [-π, π]
    assert -np.pi <= auv.roll <= np.pi
    assert -np.pi <= auv.pitch <= np.pi
    assert -np.pi <= auv.heading <= np.pi


def test_ntnu_current_effects():
    """Test ocean current effects."""
    auv = NTNU()
    auv.reset()
    
    action = np.array([0.5, 0, 0])
    
    # Step without current
    state1 = auv.step(action, dt=0.1, nu_c=np.zeros(6))
    pos1 = auv.position.copy()
    
    # Reset and step with current
    auv.reset()
    nu_c = np.array([0.5, 0, 0, 0, 0, 0])  # Current in surge
    state2 = auv.step(action, dt=0.1, nu_c=nu_c)
    pos2 = auv.position.copy()
    
    # Positions should be different
    assert not np.allclose(pos1, pos2)


def test_ntnu_validate_action():
    """Test action validation."""
    auv = NTNU()
    
    # Valid action
    action = np.array([0.5, 0.2, -0.3])
    validated = auv.validate_action(action)
    assert np.allclose(validated, action)
    
    # Out of bounds action (should clip)
    action_invalid = np.array([1.5, -2.0, 3.0])
    validated = auv.validate_action(action_invalid)
    assert 0 <= validated[0] <= 1
    assert -1 <= validated[1] <= 1
    assert -1 <= validated[2] <= 1


def test_ntnu_validate_action_rejects_non_1d_action():
    """NTNU action 必须是严格 1D 三通道向量。"""
    auv = NTNU()

    with pytest.raises(ValueError, match="shape"):
        auv.validate_action(np.zeros((3, 1)))


def test_ntnu_chi_upsilon():
    """Test course angle and flight path angle computation."""
    config = NTNUConfig()
    config.initial_velocity = np.array([1.0, 0.5, -0.2])  # Moving in NE direction, descending
    
    auv = NTNU(config)
    auv.reset()
    
    # Take a step to compute position_dot
    auv.step(np.array([0.5, 0, 0]), dt=0.1)
    
    # chi and upsilon should be computed
    chi = auv.chi
    upsilon = auv.upsilon
    
    assert -np.pi <= chi <= np.pi
    assert -np.pi/2 <= upsilon <= np.pi/2


def test_ntnu_stability():
    """Test numerical stability over many steps."""
    auv = NTNU()
    auv.reset()
    
    action = np.array([0.6, 0.1, -0.05])
    
    for i in range(1000):
        state = auv.step(action, dt=0.1)
        
        # Check for NaN or Inf
        assert np.isfinite(state).all(), f"Numerical instability at step {i}"
        
        # Check reasonable bounds
        assert np.linalg.norm(auv.position) < 1000, f"Position exploded at step {i}"
        assert np.linalg.norm(auv.velocity) < 10, f"Velocity exploded at step {i}"


def test_ntnu_config():
    """Test custom configuration."""
    config = NTNUConfig()
    config.mass = 20.0
    config.thrust_max = 20.0
    config.step_size = 0.05
    
    auv = NTNU(config)
    
    assert auv.mass == 20.0
    assert auv.config.thrust_max == 20.0
    assert auv.config.step_size == 0.05


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

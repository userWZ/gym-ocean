"""
Unit tests for ocean environment components.
"""

import pytest
import numpy as np


class TestSimpleCurrent:
    """Test simple current model."""
    
    def test_initialization(self):
        """Test simple current initialization."""
        from environment.ocean import SimpleCurrent
        
        current = SimpleCurrent(
            mu=0.2,
            V_min=0.0,
            V_max=1.0,
            V_init=0.5,
            dt=0.1
        )
        
        assert current.V_current == 0.5
        assert current.V_min == 0.0
        assert current.V_max == 1.0
        assert current.mu == 0.2
    
    def test_reset(self):
        """Test current reset."""
        from environment.ocean import SimpleCurrent
        
        current = SimpleCurrent()
        current.V_current = 0.8
        
        # Reset to specific value
        current.reset(V_init=0.3)
        assert current.V_current == 0.3
        
        # Random reset
        current.reset()
        assert 0 <= current.V_current <= 1.0
    
    def test_simulate_step(self):
        """Test current evolution."""
        from environment.ocean import SimpleCurrent
        
        current = SimpleCurrent(V_max=1.0, dt=0.1)
        current.reset(V_init=0.5)
        
        initial_V = current.V_current
        
        # Run simulation
        for _ in range(10):
            current.simulate_step()
        
        # Current should have evolved
        # (may stay same due to randomness, but should be in bounds)
        assert 0 <= current.V_current <= 1.0
    
    def test_velocity_ned(self):
        """Test NED velocity computation."""
        from environment.ocean import SimpleCurrent
        
        current = SimpleCurrent()
        current.reset(V_init=1.0, alpha_init=0.0, beta_init=0.0)
        
        vel_ned = current.get_velocity_ned()
        
        assert vel_ned.shape == (3,)
        # With alpha=0, beta=0, should be mostly North
        assert abs(vel_ned[0] - 1.0) < 0.1
    
    def test_velocity_body(self):
        """Test body frame velocity."""
        from environment.ocean import SimpleCurrent
        
        current = SimpleCurrent()
        current.reset(V_init=1.0, alpha_init=0.0, beta_init=0.0)
        
        # Vehicle state: zero attitude
        vehicle_state = np.zeros(12)
        
        vel_body = current.get_velocity_body(vehicle_state)
        
        assert vel_body.shape == (6,)
        # Should match NED when attitude is zero
        vel_ned = current.get_velocity_ned()
        np.testing.assert_array_almost_equal(vel_body[:3], vel_ned)


class TestJONSWAPCurrent:
    """Test JONSWAP current model."""
    
    def test_initialization(self):
        """Test JONSWAP initialization."""
        from environment.ocean import JONSWAPCurrent
        
        current = JONSWAPCurrent(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            current_strength=1.0
        )
        
        assert current.current_strength == 1.0
        assert current.time == 0.0
        assert current.random_phase is None
    
    def test_reset(self):
        """Test JONSWAP reset."""
        from environment.ocean import JONSWAPCurrent
        
        current = JONSWAPCurrent()
        current.time = 10.0
        current.random_phase = np.random.rand(10, 10)
        
        current.reset()
        
        assert current.time == 0.0
        assert current.random_phase is None
    
    def test_simulate_step(self):
        """Test time advancement."""
        from environment.ocean import JONSWAPCurrent
        
        current = JONSWAPCurrent(dt=0.1)
        current.reset()
        
        initial_time = current.time
        current.simulate_step()
        
        assert current.time == initial_time + 0.1
    
    def test_get_current_at_position(self):
        """Test position-based current query."""
        from environment.ocean import JONSWAPCurrent
        
        current = JONSWAPCurrent(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            current_strength=1.0
        )
        current.reset()
        
        u, v = current.get_current_at_position(50, 50, -25)
        
        assert isinstance(u, (float, np.floating))
        assert isinstance(v, (float, np.floating))
        # Current should be reasonable
        speed = np.sqrt(u**2 + v**2)
        assert speed >= 0


class TestTerrain:
    """Test terrain model."""
    
    def test_initialization(self):
        """Test terrain initialization."""
        from environment.terrain import Terrain
        
        # Default flat terrain
        terrain = Terrain(default_depth=50.0)
        
        assert terrain.default_depth == 50.0
        assert terrain.terrain_data is not None
    
    def test_depth_query(self):
        """Test depth at position."""
        from environment.terrain import Terrain
        
        terrain = Terrain(default_depth=50.0)
        
        depth = terrain.get_depth_at_position(50, 50)
        
        assert isinstance(depth, (float, np.floating))
        assert depth > 0  # Depth should be positive
    
    def test_safety_check(self):
        """Test seafloor clearance check."""
        from environment.terrain import Terrain
        
        terrain = Terrain(default_depth=50.0)
        
        # Safe position (25m deep in 50m water)
        is_safe = terrain.is_above_seafloor(50, 50, -25, margin=2.0)
        assert is_safe == True
        
        # Unsafe position (60m deep in 50m water)
        is_safe = terrain.is_above_seafloor(50, 50, -60, margin=2.0)
        assert is_safe == False
    
    def test_clearance(self):
        """Test clearance calculation."""
        from environment.terrain import Terrain
        
        terrain = Terrain(default_depth=50.0)
        
        # At 25m depth in 50m water
        clearance = terrain.get_clearance(50, 50, -25)
        
        assert clearance > 0  # Should be about 25m clearance
        assert abs(clearance - 25.0) < 5.0  # Approximately 25m


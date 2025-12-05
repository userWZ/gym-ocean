"""
Unit tests for simulation components.
"""

import pytest
import numpy as np


class TestIntegrators:
    """Test numerical integrators."""
    
    def test_euler_integrator(self):
        """Test Euler integration."""
        from gym_ocean.vehicles.integrators import EulerIntegrator
        
        integrator = EulerIntegrator()
        
        # Simple ODE: dy/dt = y (solution: y = y0 * e^t)
        def f(y, u):
            return y
        
        y0 = 1.0
        h = 0.1
        u = 0.0
        
        y_next = integrator.step(f, y0, h, u)
        
        # Euler: y_next = y0 + h * f(y0) = 1.0 + 0.1 * 1.0 = 1.1
        np.testing.assert_almost_equal(y_next, 1.1)
    
    def test_rk4_integrator(self):
        """Test RK4 integration."""
        from gym_ocean.vehicles.integrators import RK4Integrator
        
        integrator = RK4Integrator()
        
        # Simple ODE: dy/dt = -y (decay)
        def f(y, u):
            return -y
        
        y0 = 1.0
        h = 0.1
        u = 0.0
        
        y_next = integrator.step(f, y0, h, u)
        
        # Should be more accurate than Euler
        assert y_next < y0  # Decaying
        assert y_next > 0  # Still positive
    
    def test_rk45_integrator(self):
        """Test RK45 integration."""
        from gym_ocean.vehicles.integrators import RK45Integrator
        
        integrator = RK45Integrator()
        
        # Vector ODE
        def f(y, u):
            return np.array([y[1], -y[0]])  # Harmonic oscillator
        
        y0 = np.array([1.0, 0.0])
        h = 0.01
        u = 0.0
        
        y_next = integrator.step(f, y0, h, u)
        
        assert y_next.shape == (2,)
        # Energy should be approximately conserved
        energy0 = 0.5 * (y0[0]**2 + y0[1]**2)
        energy1 = 0.5 * (y_next[0]**2 + y_next[1]**2)
        np.testing.assert_almost_equal(energy0, energy1, decimal=3)


class TestCollisionDetector:
    """Test collision detector."""
    
    def test_initialization(self):
        """Test collision detector initialization."""
        from gym_ocean.envs.components.collision_detector import CollisionDetector
        
        detector = CollisionDetector(vehicle_radius=1.5)
        
        assert detector.vehicle_radius == 1.5
    
    def test_collision_detection(self, collision_detector):
        """Test collision detection."""
        vehicle_state = np.array([0, 0, -10, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        
        # Create a mock obstacle
        class MockObstacle:
            def __init__(self, pos, rad):
                self.position = pos
                self.radius = rad
        
        # No collision
        obstacles = [MockObstacle(np.array([100, 0, -10]), 5.0)]
        collision_info = collision_detector.check_collisions(vehicle_state, obstacles)
        
        assert collision_info['collided'] == False
        
        # Collision
        obstacles = [MockObstacle(np.array([0.5, 0, -10]), 0.3)]
        collision_info = collision_detector.check_collisions(vehicle_state, obstacles)
        
        assert collision_info['collided'] == True
        assert collision_info['obstacle_id'] == 0


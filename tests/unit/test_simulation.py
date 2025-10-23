"""
Unit tests for simulation components.
"""

import pytest
import numpy as np


class TestIntegrators:
    """Test numerical integrators."""
    
    def test_euler_integrator(self):
        """Test Euler integration."""
        from gym_ocean.simulation.integrators import EulerIntegrator
        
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
        from gym_ocean.simulation.integrators import RK4Integrator
        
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
        from gym_ocean.simulation.integrators import RK45Integrator
        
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


class TestEpisodeManager:
    """Test episode manager."""
    
    def test_initialization(self, basic_config):
        """Test episode manager initialization."""
        from gym_ocean.simulation import EpisodeManager
        
        manager = EpisodeManager(basic_config)
        
        assert manager.max_steps == basic_config.get('max_t_steps', 2000)
        assert manager.step_count == 0
        assert manager.episode_count == 0
    
    def test_reset(self, episode_manager):
        """Test reset functionality."""
        # Modify state
        episode_manager.step_count = 100
        episode_manager.cumulative_reward = 50.0
        
        # Reset
        info = episode_manager.reset()
        
        assert episode_manager.step_count == 0
        assert episode_manager.cumulative_reward == 0.0
        assert 'episode' in info
        assert info['episode'] > 0  # Episode count should increment
    
    def test_step_tracking(self, episode_manager):
        """Test step tracking."""
        state = np.zeros(12)
        action = np.array([0.5, 0.1, 0.0])
        reward = 1.0
        observation = np.zeros(252)
        
        info = episode_manager.step(state, action, reward, observation)
        
        assert episode_manager.step_count == 1
        assert episode_manager.cumulative_reward == 1.0
        assert len(episode_manager.state_history) == 1
        assert len(episode_manager.reward_history) == 1
    
    def test_truncation(self, episode_manager):
        """Test truncation conditions."""
        # Test max steps truncation
        episode_manager.step_count = episode_manager.max_steps
        assert episode_manager.check_truncation() == True
        
        # Test min reward truncation  
        episode_manager.reset()
        episode_manager.cumulative_reward = episode_manager.min_reward - 1
        assert episode_manager.check_truncation() == True
        
        # Test normal case
        episode_manager.reset()
        assert episode_manager.check_truncation() == False
    
    def test_episode_statistics(self, episode_manager):
        """Test episode statistics collection."""
        # Run a short episode
        for i in range(10):
            state = np.random.randn(12)
            action = np.random.randn(3)
            reward = np.random.randn()
            obs = np.random.randn(252)
            episode_manager.step(state, action, reward, obs)
        
        # Finalize
        summary = episode_manager.finalize_episode(success=True)
        
        assert 'episode' in summary
        assert 'steps' in summary
        assert 'reward' in summary
        assert 'success' in summary
        assert summary['success'] == True
        
        # Check statistics
        stats = episode_manager.get_statistics()
        assert stats['episode_count'] == 1
        assert stats['success_rate'] == 1.0


class TestPhysicsEngine:
    """Test physics engine."""
    
    def test_initialization(self, basic_config):
        """Test physics engine initialization."""
        from gym_ocean.simulation import AnalyticalPhysicsEngine
        
        engine = AnalyticalPhysicsEngine(basic_config)
        
        assert engine.dt == basic_config['step_size']
        assert engine.time == 0.0
    
    def test_reset(self, physics_engine):
        """Test reset functionality."""
        physics_engine.time = 10.0
        physics_engine.reset()
        
        assert physics_engine.time == 0.0
    
    def test_collision_detection(self, physics_engine):
        """Test collision detection."""
        vehicle_state = np.array([0, 0, -10, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        
        # Create a mock obstacle
        class MockObstacle:
            def __init__(self, pos, rad):
                self.position = pos
                self.radius = rad
        
        # No collision
        obstacles = [MockObstacle(np.array([100, 0, -10]), 5.0)]
        collision_info = physics_engine.check_collisions(vehicle_state, obstacles)
        
        assert collision_info['collided'] == False
        
        # Collision
        obstacles = [MockObstacle(np.array([0.5, 0, -10]), 0.3)]
        collision_info = physics_engine.check_collisions(vehicle_state, obstacles)
        
        assert collision_info['collided'] == True
        assert collision_info['obstacle_id'] == 0


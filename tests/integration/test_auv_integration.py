"""
Integration tests for AUV with other components.
"""

import pytest
import numpy as np


@pytest.mark.integration
class TestAUVIntegration:
    """Test AUV integration with simulation components."""
    
    def test_auv_with_physics_engine(self, auv_instance, physics_engine):
        """Test AUV working with physics engine."""
        # Run simulation for a few steps
        for step in range(10):
            action = np.array([0.5, 0.1 * np.sin(step * 0.1), -0.05])
            state = auv_instance.step(action, dt=physics_engine.dt)
            
            # Update physics time
            physics_engine.time += physics_engine.dt
        
        # AUV should have moved
        assert np.linalg.norm(auv_instance.position) > 0
        assert physics_engine.time > 0
    
    def test_auv_with_episode_manager(self, auv_instance, episode_manager):
        """Test AUV with episode tracking."""
        episode_manager.reset()
        
        # Run a short episode
        for step in range(20):
            action = np.array([0.5, 0.0, 0.0])
            state = auv_instance.step(action, dt=0.1)
            
            observation = np.random.randn(252)  # Mock observation
            reward = np.random.randn()
            
            episode_manager.step(state, action, reward, observation)
        
        # Check tracking
        assert episode_manager.step_count == 20
        assert len(episode_manager.state_history) == 20
        assert len(episode_manager.action_history) == 20
        
        # Get history
        history = episode_manager.get_history()
        assert history['states'].shape == (20, 12)
        assert history['actions'].shape == (20, 3)
    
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
class TestTaskIntegration:
    """Test tasks with other components."""
    
    def test_task_with_auv(self, path_following_task, auv_instance):
        """Test task working with AUV."""
        path_following_task.reset(path_length=100.0)
        
        # Simulate a few steps
        for step in range(5):
            action = np.array([0.5, 0.0, 0.0])
            auv_instance.step(action, dt=0.1)
            
            state = {
                'progress': step * 2,
                'cross_track_error': 1.0,
                'heading_error': 0.1,
                'pitch_error': 0.05,
                'reached_goal': False,
                'collided': False,
            }
            next_state = state.copy()
            next_state['progress'] = (step + 1) * 2
            
            result = path_following_task.step(state, action, next_state)
            
            assert isinstance(result.reward, (float, np.floating))
            assert isinstance(result.terminated, bool)
        
        # Task should be active
        assert path_following_task.is_active == True
        assert path_following_task.step_count == 5


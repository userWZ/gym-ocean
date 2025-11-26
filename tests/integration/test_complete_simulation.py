"""
Complete simulation integration tests.
"""

import pytest
import numpy as np


@pytest.mark.integration
@pytest.mark.slow
class TestCompleteSimulation:
    """Test complete simulation with all components."""
    
    def test_minimal_simulation(self, auv_instance, path_following_task, episode_manager):
        """Test minimal complete simulation loop."""
        # Reset everything
        auv_instance.reset()
        path_following_task.reset(path_length=100.0)
        episode_manager.reset()
        
        # Run simulation
        max_steps = 50
        for step in range(max_steps):
            # Generate action
            action = np.array([0.5, 0.0, 0.0])
            
            # Step AUV
            state = auv_instance.step(action, dt=0.1)
            
            # Mock state dict for task
            state_dict = {
                'progress': step * 1.0,
                'cross_track_error': np.random.randn() * 0.5,
                'heading_error': np.random.randn() * 0.1,
                'pitch_error': np.random.randn() * 0.1,
                'reached_goal': False,
                'collided': False,
            }
            next_state_dict = state_dict.copy()
            next_state_dict['progress'] += 1.0
            
            # Evaluate task
            result = path_following_task.step(state_dict, action, next_state_dict)
            
            # Track episode
            observation = np.random.randn(252)
            episode_manager.step(state, action, result.reward, observation)
            
            if result.terminated or result.truncated:
                break
        
        # Verify simulation ran
        assert episode_manager.step_count > 0
        assert path_following_task.step_count > 0
        assert auv_instance.total_energy_consumed > 0
    
    def test_simulation_with_different_tasks(self, auv_instance, episode_manager):
        """Test simulation with different task types."""
        from gym_ocean.envs.tasks import PathFollowingTask, ObstacleAvoidanceTask, EnergyEfficiencyTask
        
        task_config = {
            'max_steps': 50,
            'max_cross_track_error': 20.0,
            'energy_budget': 500.0,
        }
        
        tasks = [
            PathFollowingTask(task_config),
            ObstacleAvoidanceTask(task_config),
            EnergyEfficiencyTask(task_config),
        ]
        
        for task in tasks:
            # Reset
            auv_instance.reset()
            task.reset(path_length=100.0)
            episode_manager.reset()
            
            # Run short episode
            for step in range(10):
                action = np.array([0.5, 0.0, 0.0])
                state = auv_instance.step(action, dt=0.1)
                
                state_dict = {
                    'progress': step,
                    'cross_track_error': 1.0,
                    'heading_error': 0.1,
                    'pitch_error': 0.0,
                    'reached_goal': False,
                    'collided': False,
                    'closest_obstacle_distance': 10.0,
                    'goal_distance': 100 - step,
                    'energy_step': 5.0,
                }
                
                result = task.step({}, action, state_dict)
                assert isinstance(result.reward, (float, np.floating))
            
            # All tasks should work
            assert task.step_count == 10


@pytest.mark.integration
class TestComponentInteraction:
    """Test interactions between different components."""
    
    def test_all_components_together(self, auv_instance, path_follower, waypoint_manager,
                                     episode_manager, path_following_task):
        """Test all major components working together."""
        # Reset all
        auv_instance.reset()
        path_follower.reset()
        waypoint_manager.reset()
        episode_manager.reset()
        path_following_task.reset(path_length=200.0)
        
        # Simulate
        for step in range(20):
            # Action
            action = np.array([0.6, 0.0, 0.0])
            
            # AUV dynamics
            state = auv_instance.step(action, dt=0.1)
            
            # Waypoint tracking
            wp_info = waypoint_manager.update(auv_instance.position)
            
            # Task evaluation
            task_state = {
                'progress': step * 2.0,
                'cross_track_error': 0.5,
                'heading_error': 0.05,
                'pitch_error': 0.02,
                'reached_goal': wp_info['all_reached'],
                'collided': False,
            }
            result = path_following_task.step({}, action, task_state)
            
            # Episode tracking
            observation = np.random.randn(252)
            episode_manager.step(state, action, result.reward, observation)
        
        # All components should have been updated
        assert episode_manager.step_count == 20
        assert path_following_task.step_count == 20
        # Check AUV moved (position should not be all zeros)
        assert not np.allclose(auv_instance.position, np.zeros(3))


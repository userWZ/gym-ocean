"""
Unit tests for task implementations.
"""

import pytest
import numpy as np


class TestPathFollowingTask:
    """Test path following task."""
    
    def test_initialization(self, task_config):
        """Test task initialization."""
        from gym_ocean.envs.tasks import PathFollowingTask
        
        task = PathFollowingTask(task_config)
        
        assert task.max_steps == task_config['max_steps']
        assert task.max_cross_track_error == task_config['max_cross_track_error']
    
    def test_reset(self, path_following_task):
        """Test reset functionality."""
        # Modify state
        path_following_task._step_count = 100
        path_following_task._cumulative_reward = 50.0
        
        # Reset
        info = path_following_task.reset(path_length=150.0)
        
        assert path_following_task.step_count == 0
        assert path_following_task.cumulative_reward == 0.0
        assert info['task_type'] == 'path_following'
        assert path_following_task.path_length == 150.0
    
    def test_reward_computation(self, path_following_task):
        """Test reward computation."""
        state = {
            'progress': 0,
            'cross_track_error': 2.0,
            'heading_error': 0.1,
            'pitch_error': 0.05,
        }
        next_state = {
            'progress': 5,  # Made progress
            'cross_track_error': 1.5,  # Improved
            'heading_error': 0.05,  # Improved
            'pitch_error': 0.02,  # Improved
            'reached_goal': False,
            'collided': False,
        }
        action = np.array([0.5, 0.1, 0.0])
        
        reward = path_following_task.compute_reward(state, action, next_state)
        
        # Should have positive reward due to progress
        assert reward > 0  # Progress reward should dominate
    
    def test_termination_conditions(self, path_following_task):
        """Test termination conditions."""
        # Not terminated initially
        state = {'reached_goal': False, 'cross_track_error': 1.0, 'collided': False}
        assert path_following_task.is_terminated(state) == False
        
        # Terminated when goal reached
        state = {'reached_goal': True}
        assert path_following_task.is_terminated(state) == True
    
    def test_truncation_conditions(self, path_following_task):
        """Test truncation conditions."""
        # Not truncated initially
        state = {'cross_track_error': 1.0, 'collided': False}
        assert path_following_task.is_truncated(state) == False
        
        # Truncated on collision
        state = {'collided': True}
        assert path_following_task.is_truncated(state) == True
        
        # Truncated on excessive error
        state = {'cross_track_error': 25.0, 'collided': False}
        assert path_following_task.is_truncated(state) == True
        
        # Truncated on timeout
        path_following_task._step_count = path_following_task.max_steps
        state = {'cross_track_error': 1.0, 'collided': False}
        assert path_following_task.is_truncated(state) == True


class TestObstacleAvoidanceTask:
    """Test obstacle avoidance task."""
    
    def test_initialization(self, task_config):
        """Test task initialization."""
        from gym_ocean.envs.tasks import ObstacleAvoidanceTask
        
        task = ObstacleAvoidanceTask(task_config)
        
        assert task.safety_distance > 0
        assert task.collision_penalty < 0
    
    def test_collision_penalty(self, obstacle_avoidance_task):
        """Test collision penalty."""
        state = {}
        next_state = {'collided': True, 'closest_obstacle_distance': 0.5}
        action = np.array([0.5, 0.0, 0.0])
        
        reward = obstacle_avoidance_task.compute_reward(state, action, next_state)
        
        # Should be large negative penalty
        assert reward == obstacle_avoidance_task.collision_penalty
    
    def test_proximity_penalty(self, obstacle_avoidance_task):
        """Test proximity penalty."""
        state = {'goal_distance': 100.0}
        next_state = {
            'collided': False,
            'closest_obstacle_distance': 2.0,  # Within safety distance
            'goal_distance': 95.0,
        }
        action = np.array([0.5, 0.0, 0.0])
        
        reward = obstacle_avoidance_task.compute_reward(state, action, next_state)
        
        # Should have penalty component (but also progress reward)
        assert isinstance(reward, (float, np.floating))


class TestEnergyEfficiencyTask:
    """Test energy efficiency task."""
    
    def test_initialization(self, task_config):
        """Test task initialization."""
        from gym_ocean.envs.tasks import EnergyEfficiencyTask
        
        task = EnergyEfficiencyTask(task_config)
        
        assert task.energy_budget == task_config['energy_budget']
        assert task.energy_penalty_weight > 0
    
    def test_energy_penalty(self, energy_efficiency_task):
        """Test energy consumption penalty."""
        state = {'progress': 0}
        next_state = {
            'progress': 5,
            'energy_step': 10.0,  # Energy consumed this step
            'reached_goal': False,
        }
        action = np.array([0.8, 0.0, 0.0])  # High thrust
        
        reward = energy_efficiency_task.compute_reward(state, action, next_state)
        
        # Should include energy penalty
        assert isinstance(reward, (float, np.floating))
        assert energy_efficiency_task.total_energy_used == 10.0
    
    def test_efficiency_bonus(self, energy_efficiency_task):
        """Test efficiency bonus on completion."""
        energy_efficiency_task.total_energy_used = 500.0  # Only used 50%
        
        state = {'progress': 95}
        next_state = {
            'progress': 100,
            'energy_step': 5.0,
            'reached_goal': True,  # Completed
        }
        action = np.array([0.5, 0.0, 0.0])
        
        reward = energy_efficiency_task.compute_reward(state, action, next_state)
        
        # Should include efficiency bonus
        assert reward > 0  # Bonus should be significant
    
    def test_budget_truncation(self, energy_efficiency_task):
        """Test energy budget truncation."""
        energy_efficiency_task.total_energy_used = 1100.0  # Exceeded budget
        
        state = {}
        assert energy_efficiency_task.is_truncated(state) == True


class TestTaskInterface:
    """Test task base class interface."""
    
    def test_task_properties(self, path_following_task):
        """Test task properties."""
        assert path_following_task.is_active == True
        assert path_following_task.step_count == 0
        assert path_following_task.cumulative_reward == 0.0
    
    def test_task_step_method(self, path_following_task):
        """Test task step method."""
        state = {'progress': 0}
        action = np.array([0.5, 0.0, 0.0])
        next_state = {'progress': 5, 'reached_goal': False, 'collided': False, 'cross_track_error': 1.0, 'heading_error': 0.1, 'pitch_error': 0.05}
        
        result = path_following_task.step(state, action, next_state)
        
        # Check result type
        from gym_ocean.core.task import TaskResult
        assert isinstance(result, TaskResult)
        
        # Check fields
        assert isinstance(result.reward, (float, np.floating))
        assert isinstance(result.terminated, bool)
        assert isinstance(result.truncated, bool)
        assert isinstance(result.info, dict)
        
        # Step count should increment
        assert path_following_task.step_count == 1


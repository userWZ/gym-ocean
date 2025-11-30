"""
Unit tests for PrimaryTask implementations.

Tests the new architecture with PrimaryTask for objectives/termination
and RewardComposer for flexible reward composition.
"""

import pytest
import numpy as np


class TestPathFollowingPrimaryTask:
    """Test path following primary task."""

    def test_initialization(self, task_config):
        """Test task initialization."""
        from gym_ocean.tasks import PathFollowingPrimaryTask

        task = PathFollowingPrimaryTask(task_config)

        assert task.name == 'path_following'
        assert task.max_cross_track_error == task_config['max_cross_track_error']

    def test_reset(self, path_following_primary_task):
        """Test reset functionality."""
        info = path_following_primary_task.reset(path_length=150.0)

        assert info['task_name'] == 'path_following'
        assert path_following_primary_task.path_length == 150.0

    def test_success_condition(self, path_following_primary_task):
        """Test success detection."""
        # Not successful initially
        state = {'reached_goal': False, 'progress': 50.0}
        status = path_following_primary_task.step(state)
        assert status.terminated == False

        # Successful when goal reached
        state = {'reached_goal': True, 'progress': 100.0, 'collided': False}
        status = path_following_primary_task.step(state)
        assert status.terminated == True
        assert status.info.get('success', False) == True

    def test_failure_conditions(self, path_following_primary_task):
        """Test failure/truncation conditions."""
        # Collision causes truncation
        state = {'collided': True, 'cross_track_error': 1.0}
        status = path_following_primary_task.step(state)
        assert status.truncated == True

        # Excessive cross-track error causes truncation
        path_following_primary_task.reset(path_length=100.0)
        state = {'collided': False, 'cross_track_error': 25.0}
        status = path_following_primary_task.step(state)
        assert status.truncated == True


class TestHoverPrimaryTask:
    """Test hover primary task."""

    def test_initialization(self, task_config):
        """Test task initialization."""
        from gym_ocean.tasks import HoverPrimaryTask

        task = HoverPrimaryTask(task_config)

        assert task.name == 'hover'

    def test_reset(self, hover_primary_task):
        """Test reset functionality."""
        target = np.array([10, 20, -15])
        info = hover_primary_task.reset(target_position=target)

        assert info['task_name'] == 'hover'
        assert np.allclose(hover_primary_task.target_position, target)

    def test_success_condition(self, hover_primary_task):
        """Test success detection for hover."""
        # At target position
        state = {
            'position': np.array([0, 0, -10]),
            'collided': False,
        }
        status = hover_primary_task.step(state)

        # Hover task typically doesn't terminate on success (continuous)
        assert isinstance(status.terminated, bool)


class TestRewardComposer:
    """Test reward composition system."""

    def test_create_composer(self):
        """Test creating reward composer."""
        from gym_ocean.rewards import create_reward_composer

        composer = create_reward_composer(
            components=['tracking', 'energy'],
            weights={'tracking': 1.0, 'energy': 0.1}
        )

        assert 'tracking' in composer.get_weights()
        assert 'energy' in composer.get_weights()

    def test_compute_rewards(self, reward_composer):
        """Test reward computation."""
        state = {}
        action = np.array([0.5, 0.0, 0.0])
        next_state = {
            'cross_track_error': 1.0,
            'heading_error': 0.1,
            'pitch_error': 0.05,
            'progress': 5.0,
            'energy_step': 10.0,
        }

        reward, info = reward_composer.compute(state, action, next_state)

        assert isinstance(reward, (float, np.floating))
        assert 'reward_components' in info

    def test_weight_modification(self, reward_composer):
        """Test modifying reward weights."""
        reward_composer.set_weight('tracking', 2.0)
        weights = reward_composer.get_weights()

        assert weights['tracking'] == 2.0


class TestCostComposer:
    """Test cost composition for Safe RL."""

    def test_create_cost_composer(self):
        """Test creating cost composer."""
        from gym_ocean.rewards import create_cost_composer

        composer = create_cost_composer(
            components=['collision', 'velocity']
        )

        assert composer is not None

    def test_compute_costs(self, cost_composer):
        """Test cost computation."""
        state = {}
        action = np.array([0.5, 0.0, 0.0])
        next_state = {
            'collided': False,
            'closest_obstacle_distance': 10.0,
            'velocity': np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }

        cost, info = cost_composer.compute(state, action, next_state)

        assert isinstance(cost, (float, np.floating))
        assert cost >= 0  # Costs are non-negative

    def test_collision_cost(self, cost_composer):
        """Test collision triggers cost."""
        state = {}
        action = np.array([0.5, 0.0, 0.0])
        next_state = {
            'collided': True,
            'closest_obstacle_distance': 0.5,
            'velocity': np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }

        cost, info = cost_composer.compute(state, action, next_state)

        # Collision should trigger positive cost
        assert cost > 0


class TestTaskInterface:
    """Test task base class interface."""

    def test_task_status_structure(self, path_following_primary_task):
        """Test TaskStatus structure."""
        from gym_ocean.tasks import TaskStatus

        state = {
            'progress': 5.0,
            'reached_goal': False,
            'collided': False,
            'cross_track_error': 1.0,
        }

        status = path_following_primary_task.step(state)

        assert isinstance(status, TaskStatus)
        assert isinstance(status.terminated, bool)
        assert isinstance(status.truncated, bool)
        assert isinstance(status.info, dict)

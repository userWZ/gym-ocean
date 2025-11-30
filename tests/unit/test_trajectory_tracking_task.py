"""
Unit tests for TrajectoryTrackingPrimaryTask.
"""

import numpy as np
import pytest

from gym_ocean.tasks import TrajectoryTrackingPrimaryTask, TaskStatus


class TestTrajectoryTrackingPrimaryTask:
    """Test TrajectoryTrackingPrimaryTask class."""

    @pytest.fixture
    def task_config(self):
        """Create test task configuration."""
        return {
            'max_position_error': 20.0,
            'max_steps': 2000,
        }

    @pytest.fixture
    def task(self, task_config):
        """Create TrajectoryTrackingPrimaryTask instance."""
        return TrajectoryTrackingPrimaryTask(task_config)

    def test_initialization(self, task, task_config):
        """Test task initialization."""
        assert task.name == 'trajectory_tracking'
        assert task.max_position_error == task_config['max_position_error']

    def test_reset(self, task):
        """Test task reset."""
        info = task.reset(trajectory_duration=100.0)

        assert task.trajectory_duration == 100.0
        assert info['task_name'] == 'trajectory_tracking'
        assert info['trajectory_duration'] == 100.0

    def test_success_on_completion(self, task):
        """Test success when trajectory is complete with small errors."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([1.0, 0.0, 0.0]),  # Small error (norm = 1.0)
            'trajectory_complete': True,
            'collided': False,
        }

        status = task.step(state)
        assert status.terminated == True

    def test_not_terminated_when_incomplete(self, task):
        """Test not terminated when trajectory incomplete."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'trajectory_complete': False,
            'collided': False,
        }

        status = task.step(state)
        assert status.terminated == False

    def test_truncation_on_large_position_error(self, task):
        """Test truncation due to excessive position error."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([25.0, 0.0, 0.0]),  # > 20.0 max
            'trajectory_complete': False,
            'collided': False,
        }

        status = task.step(state)
        assert status.truncated == True

    def test_truncation_on_collision(self, task):
        """Test truncation due to collision."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'trajectory_complete': False,
            'collided': True,
        }

        status = task.step(state)
        assert status.truncated == True

    def test_info_contains_task_info(self, task):
        """Test info dictionary contains task information."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([5.0, 2.0, 1.0]),
            'time_progress': 50.0,
            'trajectory_complete': False,
            'collided': False,
        }

        status = task.step(state)

        assert 'task_name' in status.info
        assert status.info['task_name'] == 'trajectory_tracking'

    def test_status_structure(self, task):
        """Test TaskStatus structure."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'trajectory_complete': False,
            'collided': False,
        }

        status = task.step(state)

        assert isinstance(status, TaskStatus)
        assert isinstance(status.terminated, bool)
        assert isinstance(status.truncated, bool)
        assert isinstance(status.info, dict)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

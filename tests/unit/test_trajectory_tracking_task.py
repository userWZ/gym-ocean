"""
Unit tests for TrajectoryTrackingTask.
"""

import numpy as np
import pytest

from gym_ocean.envs.tasks import TrajectoryTrackingTask


class TestTrajectoryTrackingTask:
    """Test TrajectoryTrackingTask class."""

    @pytest.fixture
    def task_config(self):
        """Create test task configuration."""
        return {
            'max_position_error': 20.0,
            'max_velocity_error': 5.0,
            'max_steps': 2000,
            'position_weight': 2.0,
            'velocity_weight': 1.0,
            'progress_weight': 3.0,
            'attitude_weight': 0.5,
            'completion_bonus': 100.0,
        }

    @pytest.fixture
    def task(self, task_config):
        """Create TrajectoryTrackingTask instance."""
        return TrajectoryTrackingTask(task_config)

    def test_initialization(self, task, task_config):
        """Test task initialization."""
        assert task.max_position_error == task_config['max_position_error']
        assert task.max_velocity_error == task_config['max_velocity_error']
        assert task.position_weight == task_config['position_weight']
        assert task.velocity_weight == task_config['velocity_weight']
        assert task.trajectory_duration == 0.0

    def test_reset(self, task):
        """Test task reset."""
        # Set some non-zero state
        task.trajectory_duration = 50.0
        task._step_count = 100

        # Reset with new parameters
        info = task.reset(trajectory_duration=100.0, start_time=0.0)

        assert task.trajectory_duration == 100.0
        assert task.start_time == 0.0
        assert task._step_count == 0
        assert task.previous_time_progress == 0.0
        assert info['task_type'] == 'trajectory_tracking'
        assert info['trajectory_duration'] == 100.0

    def test_compute_reward_zero_error(self, task):
        """Test reward computation with zero errors."""
        task.reset(trajectory_duration=100.0)
        task.previous_time_progress = 0.0

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.zeros(3),
            'attitude_error': np.zeros(3),
            'time_progress': 1.0,
            'trajectory_complete': False,
        }

        reward = task.compute_reward({}, np.zeros(3), state)

        # Should get progress reward (no error penalties)
        # progress_reward = 3.0 * (1.0 / 100.0) = 0.03
        assert reward > 0  # Progress reward
        assert np.isclose(reward, 0.03, atol=0.001)

    def test_compute_reward_with_position_error(self, task):
        """Test reward with position error."""
        task.reset(trajectory_duration=100.0)
        task.previous_time_progress = 0.0

        state = {
            'position_error': np.array([10.0, 0.0, 0.0]),  # 10m error
            'velocity_error': np.zeros(3),
            'attitude_error': np.zeros(3),
            'time_progress': 0.0,
            'trajectory_complete': False,
        }

        reward = task.compute_reward({}, np.zeros(3), state)

        # Should have negative reward due to position error
        assert reward < 0

    def test_compute_reward_with_velocity_error(self, task):
        """Test reward with velocity error."""
        task.reset(trajectory_duration=100.0)
        task.previous_time_progress = 0.0

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.array([2.0, 0.0, 0.0]),  # 2m/s error
            'attitude_error': np.zeros(3),
            'time_progress': 0.0,
            'trajectory_complete': False,
        }

        reward = task.compute_reward({}, np.zeros(3), state)

        # Should have negative reward due to velocity error
        assert reward < 0

    def test_compute_reward_completion_bonus(self, task):
        """Test completion bonus."""
        task.reset(trajectory_duration=100.0)
        task.previous_time_progress = 99.0

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.zeros(3),
            'attitude_error': np.zeros(3),
            'time_progress': 100.0,
            'trajectory_complete': True,
        }

        reward = task.compute_reward({}, np.zeros(3), state)

        # Should get large completion bonus
        assert reward > 90  # Bonus (100) + progress (3.0 * 1/100)

    def test_is_terminated_success(self, task):
        """Test successful termination."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([1.0, 0.0, 0.0]),  # Small error
            'velocity_error': np.array([0.5, 0.0, 0.0]),  # Small error
            'trajectory_complete': True,
        }

        assert task.is_terminated(state) == True

    def test_is_terminated_incomplete(self, task):
        """Test termination when trajectory incomplete."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.zeros(3),
            'trajectory_complete': False,
        }

        assert task.is_terminated(state) == False

    def test_is_terminated_large_errors(self, task):
        """Test that large errors prevent termination even if complete."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([50.0, 0.0, 0.0]),  # Too large
            'velocity_error': np.zeros(3),
            'trajectory_complete': True,
        }

        # Should not terminate successfully with large errors
        assert task.is_terminated(state) == False

    def test_is_truncated_timeout(self, task):
        """Test truncation due to timeout."""
        task.reset(trajectory_duration=100.0)
        task._step_count = 2000  # Reached max steps

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.zeros(3),
            'collided': False,
        }

        assert task.is_truncated(state) == True

    def test_is_truncated_position_error(self, task):
        """Test truncation due to excessive position error."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.array([25.0, 0.0, 0.0]),  # > 20.0 max
            'velocity_error': np.zeros(3),
            'collided': False,
        }

        assert task.is_truncated(state) == True

    def test_is_truncated_velocity_error(self, task):
        """Test truncation due to excessive velocity error."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.array([12.0, 0.0, 0.0]),  # > 2*5.0 tolerance
            'collided': False,
        }

        assert task.is_truncated(state) == True

    def test_is_truncated_collision(self, task):
        """Test truncation due to collision."""
        task.reset(trajectory_duration=100.0)

        state = {
            'position_error': np.zeros(3),
            'velocity_error': np.zeros(3),
            'collided': True,
        }

        assert task.is_truncated(state) == True

    def test_get_info(self, task):
        """Test info dictionary generation."""
        task.reset(trajectory_duration=100.0)
        task._step_count = 50
        task._cumulative_reward = 25.5

        state = {
            'position_error': np.array([5.0, 2.0, 1.0]),
            'velocity_error': np.array([1.0, 0.5, 0.2]),
            'attitude_error': np.array([0.1, 0.05, 0.02]),
            'time_progress': 50.0,
            'trajectory_complete': False,
        }

        info = task.get_info(state)

        # Check base info
        assert info['task_name'] == 'TrajectoryTrackingTask'
        assert info['step_count'] == 50
        assert info['cumulative_reward'] == 25.5

        # Check trajectory tracking specific info
        assert 'position_error_norm' in info
        assert 'velocity_error_norm' in info
        assert 'attitude_error_norm' in info
        assert np.isclose(info['position_error_norm'], np.sqrt(5**2 + 2**2 + 1**2))
        assert info['time_progress'] == 50.0
        assert info['trajectory_duration'] == 100.0
        assert np.isclose(info['trajectory_completion'], 50.0)
        assert info['trajectory_complete'] is False

    def test_step_integration(self, task):
        """Test full step integration."""
        task.reset(trajectory_duration=100.0)

        state = {}
        action = np.zeros(3)
        next_state = {
            'position_error': np.array([2.0, 1.0, 0.5]),
            'velocity_error': np.array([0.5, 0.2, 0.1]),
            'attitude_error': np.array([0.1, 0.05, 0.02]),
            'time_progress': 1.0,
            'trajectory_complete': False,
            'collided': False,
        }

        result = task.step(state, action, next_state)

        assert result.reward is not None
        assert result.terminated == False
        assert result.truncated == False
        assert 'position_error_norm' in result.info

    def test_progressive_time_tracking(self, task):
        """Test that time progress is tracked correctly."""
        task.reset(trajectory_duration=100.0)

        # Simulate multiple steps
        times = [0.0, 1.0, 2.0, 3.0]
        rewards = []

        for i, t in enumerate(times[1:]):
            prev_state = {'time_progress': times[i]}
            next_state = {
                'position_error': np.zeros(3),
                'velocity_error': np.zeros(3),
                'attitude_error': np.zeros(3),
                'time_progress': t,
                'trajectory_complete': False,
            }

            reward = task.compute_reward(prev_state, np.zeros(3), next_state)
            rewards.append(reward)

        # Each step should give similar progress reward
        assert all(r > 0 for r in rewards)
        assert all(np.isclose(rewards[0], r, atol=0.001) for r in rewards)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

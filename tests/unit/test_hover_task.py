"""
Comprehensive unit tests for Hover (Station-Keeping) Task.

Tests cover:
- Task initialization and configuration
- Reset functionality
- Success conditions (stability duration)
- Failure conditions (collision, excessive error)
- Position error tracking
- Stability monitoring
- Progress calculation
- Info dictionary structure
"""

import pytest
import numpy as np
from gym_ocean.tasks import HoverPrimaryTask, TaskStatus


class TestHoverTaskInitialization:
    """Test hover task initialization and configuration."""

    def test_default_initialization(self):
        """Test initialization with default config."""
        task = HoverPrimaryTask()

        assert task.name == 'hover'
        assert task.description == "Maintain position at target point"
        assert 'position' in task.required_state_keys
        assert 'collided' in task.required_state_keys

    def test_custom_config_initialization(self):
        """Test initialization with custom config."""
        config = {
            'position_tolerance': 2.0,
            'hold_duration': 50,
            'max_position_error': 30.0,
        }
        task = HoverPrimaryTask(config)

        assert task.position_tolerance == 2.0
        assert task.hold_duration == 50
        assert task.max_position_error == 30.0

    def test_default_parameters(self):
        """Test default parameter values."""
        task = HoverPrimaryTask()

        assert task.position_tolerance == 1.0
        assert task.hold_duration == 100
        assert task.max_position_error == 20.0


class TestHoverTaskReset:
    """Test hover task reset functionality."""

    def test_reset_with_target_position(self):
        """Test reset with target position."""
        task = HoverPrimaryTask()
        target = np.array([10.0, 20.0, -15.0])

        info = task.reset(target_position=target)

        assert info['task_name'] == 'hover'
        assert np.allclose(task.target_position, target)
        assert np.allclose(info['target_position'], target.tolist())
        assert task.consecutive_stable_steps == 0

    def test_reset_without_target(self):
        """Test reset without specifying target."""
        task = HoverPrimaryTask()

        info = task.reset()

        assert info['task_name'] == 'hover'
        assert task.target_position is None
        assert info['target_position'] is None

    def test_reset_clears_stability_counter(self):
        """Test that reset clears stability counter."""
        task = HoverPrimaryTask()
        task.reset(target_position=np.zeros(3))

        # Simulate some stable steps
        state = {'position': np.array([0.0, 0.0, 0.0]), 'collided': False}
        for _ in range(10):
            task.step(state)

        assert task.consecutive_stable_steps == 10

        # Reset should clear counter
        task.reset(target_position=np.zeros(3))
        assert task.consecutive_stable_steps == 0

    def test_reset_info_structure(self):
        """Test reset returns proper info dict."""
        task = HoverPrimaryTask({'position_tolerance': 0.5, 'hold_duration': 200})
        target = np.array([5.0, 10.0, -12.0])

        info = task.reset(target_position=target)

        assert 'task_name' in info
        assert 'target_position' in info
        assert 'position_tolerance' in info
        assert 'hold_duration' in info
        assert info['position_tolerance'] == 0.5
        assert info['hold_duration'] == 200


class TestHoverTaskSuccess:
    """Test hover task success conditions."""

    def test_success_after_hold_duration(self):
        """Test success when position held for required duration."""
        task = HoverPrimaryTask({'hold_duration': 5})
        target = np.array([0.0, 0.0, -10.0])
        task.reset(target_position=target)

        # Stay within tolerance for required duration
        state = {'position': np.array([0.0, 0.0, -10.0]), 'collided': False}

        # First 4 steps should not succeed
        for _ in range(4):
            status = task.step(state)
            assert status.terminated == False

        # 5th step should succeed
        status = task.step(state)
        assert status.terminated == True
        assert status.info['success'] == True

    def test_no_success_if_position_fluctuates(self):
        """Test that stability counter resets if position moves out of tolerance."""
        task = HoverPrimaryTask({'position_tolerance': 1.0, 'hold_duration': 10})
        target = np.array([0.0, 0.0, -10.0])
        task.reset(target_position=target)

        # Stable for 5 steps
        stable_state = {'position': np.array([0.0, 0.0, -10.0]), 'collided': False}
        for _ in range(5):
            task.step(stable_state)

        assert task.consecutive_stable_steps == 5

        # Move out of tolerance
        unstable_state = {'position': np.array([5.0, 0.0, -10.0]), 'collided': False}
        task.step(unstable_state)

        # Counter should reset
        assert task.consecutive_stable_steps == 0

    def test_success_with_small_position_error(self):
        """Test success when position is within tolerance."""
        task = HoverPrimaryTask({'position_tolerance': 1.0, 'hold_duration': 3})
        target = np.array([10.0, 20.0, -15.0])
        task.reset(target_position=target)

        # Position slightly off but within tolerance
        state = {
            'position': np.array([10.5, 20.3, -15.2]),  # ~0.6m error
            'collided': False
        }

        for _ in range(3):
            status = task.step(state)

        assert status.terminated == True
        assert status.info['success'] == True


class TestHoverTaskFailure:
    """Test hover task failure conditions."""

    def test_failure_on_collision(self):
        """Test failure when collision occurs."""
        task = HoverPrimaryTask()
        task.reset(target_position=np.zeros(3))

        state = {
            'position': np.array([0.0, 0.0, -10.0]),
            'collided': True
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_failure_on_seafloor_collision(self):
        """Test failure on seafloor collision."""
        task = HoverPrimaryTask()
        task.reset(target_position=np.zeros(3))

        state = {
            'position': np.array([0.0, 0.0, -10.0]),
            'collided': False,
            'seafloor_collision': True
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_failure_on_excessive_position_error(self):
        """Test failure when position error exceeds maximum."""
        task = HoverPrimaryTask({'max_position_error': 10.0})
        target = np.array([0.0, 0.0, -10.0])
        task.reset(target_position=target)

        # Position far from target (>10m)
        state = {
            'position': np.array([15.0, 0.0, -10.0]),  # 15m away
            'collided': False
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_no_failure_within_max_error(self):
        """Test no failure when error is within maximum."""
        task = HoverPrimaryTask({'max_position_error': 20.0})
        target = np.array([0.0, 0.0, -10.0])
        task.reset(target_position=target)

        # Position within max error (15m < 20m)
        state = {
            'position': np.array([15.0, 0.0, -10.0]),
            'collided': False
        }

        status = task.step(state)

        assert status.truncated == False
        assert status.terminated == False


class TestHoverTaskProgress:
    """Test hover task progress tracking."""

    def test_progress_increases_with_stability(self):
        """Test progress increases as vehicle maintains position."""
        task = HoverPrimaryTask({'hold_duration': 10})
        task.reset(target_position=np.zeros(3))

        state = {'position': np.array([0.0, 0.0, 0.0]), 'collided': False}

        # Progress should increase each step
        for i in range(5):
            status = task.step(state)
            expected_progress = (i + 1) / 10.0
            # Use stability_progress from info, not progress
            assert abs(status.info['stability_progress'] - expected_progress) < 0.01

    def test_progress_resets_on_instability(self):
        """Test progress resets when vehicle leaves tolerance."""
        task = HoverPrimaryTask({'position_tolerance': 1.0, 'hold_duration': 10})
        target = np.array([0.0, 0.0, -10.0])
        task.reset(target_position=target)

        # Build up some progress
        stable_state = {'position': target, 'collided': False}
        for _ in range(5):
            task.step(stable_state)

        assert task.get_progress(stable_state) == 0.5

        # Move out of tolerance
        unstable_state = {
            'position': np.array([10.0, 0.0, -10.0]),
            'collided': False
        }
        task.step(unstable_state)

        assert task.get_progress(unstable_state) == 0.0

    def test_progress_caps_at_one(self):
        """Test progress doesn't exceed 1.0."""
        task = HoverPrimaryTask({'hold_duration': 5})
        task.reset(target_position=np.zeros(3))

        state = {'position': np.array([0.0, 0.0, 0.0]), 'collided': False}

        # Run beyond hold_duration
        for _ in range(10):
            status = task.step(state)

        # Stability progress should be capped at 1.0
        assert status.info['stability_progress'] <= 1.0


class TestHoverTaskInfo:
    """Test hover task info dictionary."""

    def test_info_contains_required_fields(self):
        """Test info dict contains all required fields."""
        task = HoverPrimaryTask()
        target = np.array([5.0, 10.0, -15.0])
        task.reset(target_position=target)

        state = {'position': np.array([6.0, 11.0, -16.0]), 'collided': False}
        status = task.step(state)

        info = status.info

        assert 'task_name' in info
        assert 'position_error' in info
        assert 'consecutive_stable_steps' in info
        assert 'stability_progress' in info
        assert 'target_position' in info
        assert 'success' in info
        assert 'failure' in info

    def test_position_error_calculation(self):
        """Test position error is calculated correctly."""
        task = HoverPrimaryTask()
        target = np.array([0.0, 0.0, 0.0])
        task.reset(target_position=target)

        # Position 3-4-5 triangle: sqrt(3^2 + 4^2 + 0^2) = 5.0
        state = {'position': np.array([3.0, 4.0, 0.0]), 'collided': False}
        status = task.step(state)

        assert abs(status.info['position_error'] - 5.0) < 0.01

    def test_stability_progress_calculation(self):
        """Test stability progress is calculated correctly."""
        task = HoverPrimaryTask({'hold_duration': 20})
        task.reset(target_position=np.zeros(3))

        state = {'position': np.array([0.0, 0.0, 0.0]), 'collided': False}

        # After 5 steps, progress should be 5/20 = 0.25
        for _ in range(5):
            status = task.step(state)

        assert abs(status.info['stability_progress'] - 0.25) < 0.01

    def test_info_with_no_target(self):
        """Test info dict when no target is set."""
        task = HoverPrimaryTask()
        task.reset()  # No target specified

        state = {'position': np.array([1.0, 2.0, -3.0]), 'collided': False}
        status = task.step(state)

        # Should not crash, position_error should be 0
        assert status.info['position_error'] == 0.0
        assert status.info['target_position'] is None


class TestHoverTaskEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_exactly_at_tolerance_boundary(self):
        """Test behavior when exactly at tolerance boundary."""
        task = HoverPrimaryTask({'position_tolerance': 1.0, 'hold_duration': 3})
        target = np.array([0.0, 0.0, 0.0])
        task.reset(target_position=target)

        # Exactly 1.0m away (at boundary)
        state = {'position': np.array([1.0, 0.0, 0.0]), 'collided': False}

        status = task.step(state)

        # Should be considered stable (<=, not <)
        assert task.consecutive_stable_steps == 1

    def test_zero_hold_duration(self):
        """Test with very small hold duration (quick success)."""
        task = HoverPrimaryTask({'hold_duration': 1})
        task.reset(target_position=np.zeros(3))

        state = {'position': np.array([0.0, 0.0, 0.0]), 'collided': False}
        status = task.step(state)

        # Should succeed after 1 step
        assert status.terminated == True

    def test_very_large_position_error(self):
        """Test with very large position error."""
        task = HoverPrimaryTask({'max_position_error': 100.0})
        target = np.array([0.0, 0.0, 0.0])
        task.reset(target_position=target)

        # Very far position (500m)
        state = {'position': np.array([500.0, 0.0, 0.0]), 'collided': False}
        status = task.step(state)

        # Should fail (exceeds max_position_error)
        assert status.truncated == True

    def test_3d_position_error(self):
        """Test position error in 3D space."""
        task = HoverPrimaryTask({'position_tolerance': 2.0})
        target = np.array([10.0, 20.0, -15.0])
        task.reset(target_position=target)

        # Error in all 3 dimensions
        state = {
            'position': np.array([11.0, 21.0, -14.0]),  # ~sqrt(3) ≈ 1.73m
            'collided': False
        }

        status = task.step(state)

        # Should be stable (1.73 < 2.0)
        assert task.consecutive_stable_steps == 1
        assert abs(status.info['position_error'] - np.sqrt(3)) < 0.01


class TestHoverTaskIntegration:
    """Integration tests with full environment."""

    def test_full_episode_simulation(self):
        """Test a complete episode simulation."""
        task = HoverPrimaryTask({
            'position_tolerance': 1.0,
            'hold_duration': 10,
            'max_position_error': 50.0
        })

        target = np.array([20.0, 30.0, -10.0])
        task.reset(target_position=target)

        # Simulate vehicle approaching target
        positions = [
            np.array([15.0, 25.0, -8.0]),   # Far from target
            np.array([18.0, 28.0, -9.0]),   # Getting closer
            np.array([19.5, 29.5, -9.8]),   # Close but not stable
            np.array([20.0, 30.0, -10.0]),  # At target
        ]

        for pos in positions:
            state = {'position': pos, 'collided': False}
            status = task.step(state)

            if np.linalg.norm(pos - target) > 1.0:
                assert task.consecutive_stable_steps == 0
            else:
                assert task.consecutive_stable_steps > 0

        # Now hold position for required duration
        stable_state = {'position': target, 'collided': False}
        for i in range(10):
            status = task.step(stable_state)
            # Check if should be terminated at step i+1 (since we already did 4+1 steps before)
            if task.consecutive_stable_steps < 10:
                assert status.terminated == False
            else:
                assert status.terminated == True
                assert status.info['success'] == True
                break

    def test_task_with_gymnasium_env(self):
        """Test hover task integrated with AUVEnv."""
        from gym_ocean import AUVEnv
        from gym_ocean.envs.world import WorldConfig, PathConfig

        path_config = PathConfig(
            type='hover',
            hover_position=[0.0, 0.0, -10.0]
        )
        world_config = WorldConfig(path=path_config)

        env = AUVEnv(task='hover', world=world_config)

        obs, info = env.reset(seed=42)
        task_info = info['task']

        assert task_info['task_name'] == 'hover'
        assert task_info['target_position'] is not None

        # Run a few steps
        for _ in range(5):
            action = np.zeros(3)
            obs, reward, terminated, truncated, step_info = env.step(action)

            task_info = step_info['task']
            assert 'position_error' in task_info
            assert 'consecutive_stable_steps' in task_info
            assert 'stability_progress' in task_info

            if terminated or truncated:
                break

        env.close()

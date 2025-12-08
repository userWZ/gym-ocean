"""
Comprehensive unit tests for Docking Task.

Tests cover:
- Task initialization and configuration
- Reset functionality
- Success conditions (docking distance + alignment)
- Failure conditions (collision, excessive distance, seafloor)
- Approach phase tracking
- Progress calculation
- Info dictionary structure
"""

import pytest
import numpy as np
from gym_ocean.tasks import DockingPrimaryTask, TaskStatus


class TestDockingTaskInitialization:
    """Test docking task initialization and configuration."""

    def test_default_initialization(self):
        """Test initialization with default config."""
        task = DockingPrimaryTask()

        assert task.name == 'docking'
        assert task.description == "Approach and dock with target station"
        assert 'docking_distance' in task.required_state_keys
        assert 'docking_alignment' in task.required_state_keys
        assert 'collided' in task.required_state_keys

    def test_custom_config_initialization(self):
        """Test initialization with custom config."""
        config = {
            'docking_distance': 2.0,
            'alignment_threshold': np.deg2rad(15),
            'max_distance': 100.0,
        }
        task = DockingPrimaryTask(config)

        assert task.docking_distance_threshold == 2.0
        assert task.alignment_threshold == np.deg2rad(15)
        assert task.max_distance == 100.0

    def test_default_parameters(self):
        """Test default parameter values."""
        task = DockingPrimaryTask()

        assert task.docking_distance_threshold == 1.0
        assert task.alignment_threshold == np.deg2rad(10)
        assert task.max_distance == 50.0


class TestDockingTaskReset:
    """Test docking task reset functionality."""

    def test_reset_with_docking_position(self):
        """Test reset with docking position."""
        task = DockingPrimaryTask()
        docking_pos = np.array([10.0, 20.0, -15.0])

        info = task.reset(docking_position=docking_pos)

        assert info['task_name'] == 'docking'
        assert np.allclose(task.docking_position, docking_pos)
        assert np.allclose(info['docking_position'], docking_pos.tolist())
        assert task.approach_phase == 'approach'

    def test_reset_without_docking_position(self):
        """Test reset without specifying docking position."""
        task = DockingPrimaryTask()

        info = task.reset()

        assert info['task_name'] == 'docking'
        assert task.docking_position is None
        assert info['docking_position'] is None

    def test_reset_clears_approach_phase(self):
        """Test that reset clears approach phase."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        # Change approach phase
        task.approach_phase = 'docking'

        # Reset should restore to 'approach'
        task.reset(docking_position=np.zeros(3))
        assert task.approach_phase == 'approach'

    def test_reset_info_structure(self):
        """Test reset returns proper info dict."""
        task = DockingPrimaryTask({
            'docking_distance': 1.5,
            'alignment_threshold': np.deg2rad(5),
            'max_distance': 80.0
        })
        docking_pos = np.array([5.0, 10.0, -12.0])

        info = task.reset(docking_position=docking_pos)

        assert 'task_name' in info
        assert 'docking_position' in info
        assert 'docking_distance_threshold' in info
        assert 'alignment_threshold' in info
        assert 'max_distance' in info
        assert info['docking_distance_threshold'] == 1.5
        assert info['alignment_threshold'] == 5.0  # Converted to degrees
        assert info['max_distance'] == 80.0


class TestDockingTaskSuccess:
    """Test docking task success conditions."""

    def test_success_within_distance_and_alignment(self):
        """Test success when both distance and alignment are within thresholds."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 0.5,  # Within 1.0m
            'docking_alignment': np.deg2rad(5),  # Within 10 degrees
            'collided': False
        }

        status = task.step(state)

        assert status.terminated == True
        assert status.info['success'] == True

    def test_no_success_if_distance_too_large(self):
        """Test no success when distance exceeds threshold."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 2.0,  # Too far (>1.0m)
            'docking_alignment': np.deg2rad(5),  # Good alignment
            'collided': False
        }

        status = task.step(state)

        assert status.terminated == False
        assert status.info['success'] == False

    def test_no_success_if_alignment_poor(self):
        """Test no success when alignment exceeds threshold."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 0.5,  # Good distance
            'docking_alignment': np.deg2rad(15),  # Poor alignment (>10 deg)
            'collided': False
        }

        status = task.step(state)

        assert status.terminated == False
        assert status.info['success'] == False

    def test_success_exactly_at_thresholds(self):
        """Test success when exactly at thresholds."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 1.0,  # Exactly at threshold
            'docking_alignment': np.deg2rad(10),  # Exactly at threshold
            'collided': False
        }

        status = task.step(state)

        assert status.terminated == True
        assert status.info['success'] == True


class TestDockingTaskFailure:
    """Test docking task failure conditions."""

    def test_failure_on_collision(self):
        """Test failure when collision occurs."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 5.0,
            'docking_alignment': np.deg2rad(5),
            'collided': True
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_failure_on_seafloor_collision(self):
        """Test failure on seafloor collision."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 5.0,
            'docking_alignment': np.deg2rad(5),
            'collided': False,
            'seafloor_collision': True
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_failure_on_excessive_distance(self):
        """Test failure when distance exceeds maximum."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 60.0,  # Beyond max_distance
            'docking_alignment': np.deg2rad(5),
            'collided': False
        }

        status = task.step(state)

        assert status.truncated == True
        assert status.info['failure'] == True

    def test_no_failure_within_max_distance(self):
        """Test no failure when distance is within maximum."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 40.0,  # Within max_distance
            'docking_alignment': np.deg2rad(5),
            'collided': False
        }

        status = task.step(state)

        assert status.truncated == False
        assert status.terminated == False


class TestDockingTaskProgress:
    """Test docking task progress tracking."""

    def test_progress_at_start(self):
        """Test progress when far from docking station."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 50.0,  # At max distance
            'docking_alignment': np.deg2rad(20),
            'collided': False
        }

        progress = task.get_progress(state)

        assert progress == 0.0

    def test_progress_halfway(self):
        """Test progress at halfway distance."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 25.0,  # Halfway
            'docking_alignment': np.deg2rad(10),
            'collided': False
        }

        progress = task.get_progress(state)

        assert abs(progress - 0.5) < 0.01

    def test_progress_near_completion(self):
        """Test progress when very close to docking."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 5.0,  # Close to docking
            'docking_alignment': np.deg2rad(5),
            'collided': False
        }

        progress = task.get_progress(state)

        assert abs(progress - 0.9) < 0.01

    def test_progress_at_docking(self):
        """Test progress at docking position."""
        task = DockingPrimaryTask({'max_distance': 50.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 0.0,  # At docking position
            'docking_alignment': np.deg2rad(0),
            'collided': False
        }

        progress = task.get_progress(state)

        assert progress == 1.0


class TestDockingTaskInfo:
    """Test docking task info dictionary."""

    def test_info_contains_required_fields(self):
        """Test info dict contains all required fields."""
        task = DockingPrimaryTask()
        docking_pos = np.array([5.0, 10.0, -15.0])
        task.reset(docking_position=docking_pos)

        state = {
            'docking_distance': 3.0,
            'docking_alignment': np.deg2rad(12),
            'collided': False
        }
        status = task.step(state)

        info = status.info

        assert 'task_name' in info
        assert 'docking_distance' in info
        assert 'docking_alignment' in info
        assert 'docking_alignment_deg' in info
        assert 'approach_phase' in info
        assert 'docking_position' in info
        assert 'success' in info
        assert 'failure' in info

    def test_docking_distance_in_info(self):
        """Test docking distance is correctly reported."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 7.5,
            'docking_alignment': np.deg2rad(8),
            'collided': False
        }
        status = task.step(state)

        assert status.info['docking_distance'] == 7.5

    def test_alignment_reported_in_degrees(self):
        """Test alignment is reported in both radians and degrees."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        alignment_rad = np.deg2rad(12)
        state = {
            'docking_distance': 5.0,
            'docking_alignment': alignment_rad,
            'collided': False
        }
        status = task.step(state)

        assert abs(status.info['docking_alignment'] - alignment_rad) < 0.01
        assert abs(status.info['docking_alignment_deg'] - 12.0) < 0.01

    def test_info_with_no_docking_position(self):
        """Test info dict when no docking position is set."""
        task = DockingPrimaryTask()
        task.reset()  # No docking position specified

        state = {
            'docking_distance': 10.0,
            'docking_alignment': np.deg2rad(5),
            'collided': False
        }
        status = task.step(state)

        # Should not crash
        assert status.info['docking_position'] is None


class TestDockingTaskApproachPhase:
    """Test approach phase tracking."""

    def test_initial_phase_is_approach(self):
        """Test initial phase is 'approach'."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 40.0,
            'docking_alignment': np.deg2rad(30),
            'collided': False
        }
        status = task.step(state)

        assert status.info['approach_phase'] == 'approach'

    def test_phase_transitions_to_alignment(self):
        """Test phase transitions to 'alignment' when getting closer."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        # Within 3x distance threshold and 2x alignment threshold
        state = {
            'docking_distance': 2.5,  # < 3.0
            'docking_alignment': np.deg2rad(15),  # < 20 deg
            'collided': False
        }
        status = task.step(state)

        assert status.info['approach_phase'] == 'alignment'

    def test_phase_transitions_to_docking(self):
        """Test phase transitions to 'docking' when very close."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        # Within 1.5x distance threshold and 1.5x alignment threshold
        state = {
            'docking_distance': 1.2,  # < 1.5
            'docking_alignment': np.deg2rad(12),  # < 15 deg
            'collided': False
        }
        status = task.step(state)

        assert status.info['approach_phase'] == 'docking'

    def test_phase_progression_sequence(self):
        """Test full phase progression from approach to docking."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10)
        })
        task.reset(docking_position=np.zeros(3))

        # Phase 1: Approach
        state1 = {
            'docking_distance': 20.0,
            'docking_alignment': np.deg2rad(45),
            'collided': False
        }
        status1 = task.step(state1)
        assert status1.info['approach_phase'] == 'approach'

        # Phase 2: Alignment
        state2 = {
            'docking_distance': 2.5,
            'docking_alignment': np.deg2rad(15),
            'collided': False
        }
        status2 = task.step(state2)
        assert status2.info['approach_phase'] == 'alignment'

        # Phase 3: Docking
        state3 = {
            'docking_distance': 1.2,
            'docking_alignment': np.deg2rad(12),
            'collided': False
        }
        status3 = task.step(state3)
        assert status3.info['approach_phase'] == 'docking'


class TestDockingTaskEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_exactly_at_distance_boundary(self):
        """Test behavior when exactly at distance boundary."""
        task = DockingPrimaryTask({'docking_distance': 1.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 1.0,  # Exactly at threshold
            'docking_alignment': np.deg2rad(0),
            'collided': False
        }

        status = task.step(state)

        # Should succeed (<=, not <)
        assert status.terminated == True

    def test_exactly_at_alignment_boundary(self):
        """Test behavior when exactly at alignment boundary."""
        task = DockingPrimaryTask({'alignment_threshold': np.deg2rad(10)})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 0.5,
            'docking_alignment': np.deg2rad(10),  # Exactly at threshold
            'collided': False
        }

        status = task.step(state)

        # Should succeed (<=, not <)
        assert status.terminated == True

    def test_zero_distance(self):
        """Test with zero distance (perfect docking)."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 0.0,
            'docking_alignment': np.deg2rad(0),
            'collided': False
        }

        status = task.step(state)

        assert status.terminated == True
        assert status.info['docking_distance'] == 0.0

    def test_very_large_distance(self):
        """Test with very large distance."""
        task = DockingPrimaryTask({'max_distance': 100.0})
        task.reset(docking_position=np.zeros(3))

        state = {
            'docking_distance': 500.0,  # Way beyond max
            'docking_alignment': np.deg2rad(5),
            'collided': False
        }

        status = task.step(state)

        # Should fail (exceeds max_distance)
        assert status.truncated == True

    def test_missing_state_keys(self):
        """Test behavior with missing state keys."""
        task = DockingPrimaryTask()
        task.reset(docking_position=np.zeros(3))

        # Missing keys should use defaults (inf for distance/alignment, False for collided)
        state = {}

        # Should not crash, but may fail or not succeed
        # Distance=inf means not successful, not failed (unless inf > max_distance)
        try:
            status = task.step(state)
            # If max_distance is finite, inf distance should fail
            assert status.truncated == True or status.terminated == False
        except:
            pytest.fail("Task should handle missing state keys gracefully")


class TestDockingTaskIntegration:
    """Integration tests with full environment."""

    def test_full_docking_approach_simulation(self):
        """Test a complete docking approach simulation."""
        task = DockingPrimaryTask({
            'docking_distance': 1.0,
            'alignment_threshold': np.deg2rad(10),
            'max_distance': 50.0
        })

        docking_pos = np.array([20.0, 30.0, -10.0])
        task.reset(docking_position=docking_pos)

        # Simulate vehicle approaching docking station
        approach_states = [
            {'docking_distance': 45.0, 'docking_alignment': np.deg2rad(60), 'collided': False},  # Far, poor alignment
            {'docking_distance': 30.0, 'docking_alignment': np.deg2rad(40), 'collided': False},  # Approaching
            {'docking_distance': 15.0, 'docking_alignment': np.deg2rad(25), 'collided': False},  # Getting closer
            {'docking_distance': 5.0, 'docking_alignment': np.deg2rad(15), 'collided': False},   # Close
            {'docking_distance': 2.0, 'docking_alignment': np.deg2rad(8), 'collided': False},    # Very close
            {'docking_distance': 0.8, 'docking_alignment': np.deg2rad(5), 'collided': False},    # Docking
        ]

        for i, state in enumerate(approach_states):
            status = task.step(state)

            # Should not be terminated until the last step
            if i < len(approach_states) - 1:
                assert status.terminated == False, f"Should not terminate at step {i}"
            else:
                assert status.terminated == True, "Should terminate at final docking"
                assert status.info['success'] == True

    def test_task_with_gymnasium_env(self):
        """Test docking task integrated with AUVEnv."""
        from gym_ocean import AUVEnv
        from gym_ocean.envs.world import WorldConfig, PathConfig

        path_config = PathConfig(
            type='docking',
            docking_position=[50.0, 50.0, -15.0]
        )
        world_config = WorldConfig(path=path_config)

        env = AUVEnv(task='docking', world=world_config)

        obs, info = env.reset(seed=42)
        task_info = info['task']

        assert task_info['task_name'] == 'docking'
        assert task_info['docking_position'] is not None

        # Run a few steps
        for _ in range(5):
            action = np.zeros(3)
            obs, reward, terminated, truncated, step_info = env.step(action)

            task_info = step_info['task']
            assert 'docking_distance' in task_info
            assert 'docking_alignment' in task_info
            assert 'approach_phase' in task_info

            if terminated or truncated:
                break

        env.close()

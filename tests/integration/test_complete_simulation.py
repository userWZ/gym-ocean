"""
Complete simulation integration tests.

Tests the new architecture with PrimaryTask + RewardComposer.
"""

import pytest
import numpy as np


@pytest.mark.integration
@pytest.mark.slow
class TestCompleteSimulation:
    """Test complete simulation with all components."""

    def test_minimal_simulation(self, auv_instance, path_following_primary_task, episode_manager):
        """Test minimal complete simulation loop."""
        # Reset everything
        auv_instance.reset()
        path_following_primary_task.reset(path_length=100.0)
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

            # Evaluate task
            status = path_following_primary_task.step(state_dict)

            # Track episode
            observation = np.random.randn(252)
            episode_manager.step(state, action, 0.0, observation)

            if status.terminated or status.truncated:
                break

        # Verify simulation ran
        assert episode_manager.step_count > 0
        assert auv_instance.total_energy_consumed > 0

    def test_simulation_with_different_tasks(self, auv_instance, episode_manager):
        """Test simulation with different task types."""
        from gym_ocean.tasks import (
            PathFollowingPrimaryTask,
            HoverPrimaryTask,
            TrajectoryTrackingPrimaryTask,
        )

        task_config = {
            'max_steps': 50,
            'max_cross_track_error': 20.0,
            'max_position_error': 20.0,
            'max_velocity_error': 5.0,
        }

        tasks = [
            PathFollowingPrimaryTask(task_config),
            HoverPrimaryTask(task_config),
            TrajectoryTrackingPrimaryTask(task_config),
        ]

        for task in tasks:
            # Reset
            auv_instance.reset()
            if task.name == 'path_following':
                task.reset(path_length=100.0)
            elif task.name == 'hover':
                task.reset(target_position=np.array([0, 0, -10]))
            elif task.name == 'trajectory_tracking':
                task.reset(trajectory_duration=100.0)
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
                    'position': auv_instance.position,
                    'position_error': np.zeros(3),
                    'velocity_error': np.zeros(3),
                    'trajectory_complete': False,
                }

                status = task.step(state_dict)
                assert isinstance(status.terminated, bool)
                assert isinstance(status.truncated, bool)


@pytest.mark.integration
class TestComponentInteraction:
    """Test interactions between different components."""

    def test_all_components_together(self, auv_instance, path_follower, waypoint_manager,
                                     episode_manager, path_following_primary_task):
        """Test all major components working together."""
        # Reset all
        auv_instance.reset()
        path_follower.reset()
        waypoint_manager.reset()
        episode_manager.reset()
        path_following_primary_task.reset(path_length=200.0)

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
            status = path_following_primary_task.step(task_state)

            # Episode tracking
            observation = np.random.randn(252)
            episode_manager.step(state, action, 0.0, observation)

        # All components should have been updated
        assert episode_manager.step_count == 20
        # Check AUV moved (position should not be all zeros)
        assert not np.allclose(auv_instance.position, np.zeros(3))

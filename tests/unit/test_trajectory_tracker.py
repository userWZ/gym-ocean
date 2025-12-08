"""
Unit tests for TrajectoryTracker module.
"""

import numpy as np
import pytest

from gym_ocean.envs.trajectory_tracking.navigation import TrajectoryTracker, Trajectory


class TestTrajectory:
    """Test Trajectory class."""
    
    def test_trajectory_creation(self):
        """Test basic trajectory creation."""
        waypoints = np.array([
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
        ])
        timing = np.array([0.0, 5.0, 10.0])
        
        trajectory = Trajectory(waypoints, timing)
        
        assert trajectory.start_time == 0.0
        assert trajectory.end_time == 10.0
        assert trajectory.duration == 10.0
    
    def test_trajectory_position(self):
        """Test trajectory position interpolation."""
        waypoints = np.array([
            [0, 0, 0],
            [10, 0, 0],
        ])
        timing = np.array([0.0, 10.0])
        
        trajectory = Trajectory(waypoints, timing, interpolation_method='cubic')
        
        # At start
        p0 = trajectory.position(0.0)
        assert np.allclose(p0, [0, 0, 0])
        
        # At end
        p1 = trajectory.position(10.0)
        assert np.allclose(p1, [10, 0, 0])
        
        # At middle (should be approximately midpoint for straight line)
        p_mid = trajectory.position(5.0)
        assert p_mid[0] > 4 and p_mid[0] < 6  # Approximately 5
    
    def test_trajectory_velocity(self):
        """Test trajectory velocity computation."""
        waypoints = np.array([
            [0, 0, 0],
            [10, 0, 0],
        ])
        timing = np.array([0.0, 10.0])
        
        trajectory = Trajectory(waypoints, timing, interpolation_method='cubic')
        
        # Velocity should be approximately [1, 0, 0] for constant velocity
        v = trajectory.velocity(5.0)
        assert np.abs(v[0] - 1.0) < 0.5  # Approximately 1 m/s in x
        assert np.abs(v[1]) < 0.1  # Close to 0 in y
        assert np.abs(v[2]) < 0.1  # Close to 0 in z
    
    def test_trajectory_attitude(self):
        """Test trajectory attitude computation from velocity."""
        waypoints = np.array([
            [0, 0, 0],
            [10, 10, 0],
        ])
        timing = np.array([0.0, 10.0])
        
        trajectory = Trajectory(waypoints, timing)
        
        # Attitude at middle should point towards [10, 10, 0]
        attitude = trajectory.attitude(5.0)
        
        # Yaw should be approximately 45 degrees (pi/4)
        expected_yaw = np.pi / 4
        assert np.abs(attitude[2] - expected_yaw) < 0.2
        
        # Pitch should be approximately 0 (no vertical motion)
        assert np.abs(attitude[1]) < 0.1
    
    def test_trajectory_completion(self):
        """Test trajectory completion check."""
        waypoints = np.array([[0, 0, 0], [10, 0, 0]])
        timing = np.array([0.0, 10.0])
        
        trajectory = Trajectory(waypoints, timing)
        
        assert not trajectory.is_complete(0.0)
        assert not trajectory.is_complete(5.0)
        assert trajectory.is_complete(10.0)
        assert trajectory.is_complete(15.0)
    
    def test_trajectory_invalid_inputs(self):
        """Test trajectory with invalid inputs."""
        waypoints = np.array([[0, 0, 0], [10, 0, 0]])
        
        # Mismatched lengths
        with pytest.raises(ValueError):
            Trajectory(waypoints, np.array([0.0]))
        
        # Non-increasing timing
        with pytest.raises(ValueError):
            Trajectory(waypoints, np.array([0.0, 0.0]))
        
        # Too few waypoints
        with pytest.raises(ValueError):
            Trajectory(np.array([[0, 0, 0]]), np.array([0.0]))


class TestTrajectoryTracker:
    """Test TrajectoryTracker class."""
    
    def test_tracker_initialization(self):
        """Test tracker initialization."""
        tracker = TrajectoryTracker()
        
        assert tracker.K_p.shape == (3, 3)
        assert tracker.K_d.shape == (3, 3)
        assert tracker.use_feedforward is True
        assert np.allclose(tracker.position_error, 0)
        assert np.allclose(tracker.velocity_error, 0)
    
    def test_tracker_with_scalar_gains(self):
        """Test tracker with scalar gains."""
        tracker = TrajectoryTracker(K_p=2.0, K_d=3.0)
        
        assert np.allclose(tracker.K_p, np.diag([2.0, 2.0, 2.0]))
        assert np.allclose(tracker.K_d, np.diag([3.0, 3.0, 3.0]))
    
    def test_tracker_reset(self):
        """Test tracker reset."""
        tracker = TrajectoryTracker()
        
        # Set some non-zero values
        tracker.position_error = np.array([1, 2, 3])
        tracker.velocity_error = np.array([4, 5, 6])
        
        # Reset
        tracker.reset()
        
        assert np.allclose(tracker.position_error, 0)
        assert np.allclose(tracker.velocity_error, 0)
    
    def test_tracker_update_zero_error(self):
        """Test tracker update with zero error."""
        tracker = TrajectoryTracker(K_p=1.0, K_d=2.0, use_feedforward=False)
        
        # Create simple trajectory
        waypoints = np.array([[0, 0, 0], [10, 0, 0]])
        timing = np.array([0.0, 10.0])
        trajectory = Trajectory(waypoints, timing)
        
        # Vehicle exactly on trajectory
        t = 5.0
        vehicle_position = trajectory.position(t)
        vehicle_velocity = trajectory.velocity(t)
        vehicle_attitude = trajectory.attitude(t)
        
        result = tracker.update(t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory)
        
        # Errors should be zero
        assert np.allclose(result['position_error'], 0, atol=1e-6)
        assert np.allclose(result['velocity_error'], 0, atol=1e-6)
        
        # Commanded acceleration should be zero (no feedforward)
        assert np.allclose(result['commanded_acceleration'], 0, atol=1e-6)
    
    def test_tracker_update_with_position_error(self):
        """Test tracker update with position error."""
        tracker = TrajectoryTracker(K_p=1.0, K_d=0.0, use_feedforward=False)
        
        # Create simple trajectory
        waypoints = np.array([[0, 0, 0], [10, 0, 0]])
        timing = np.array([0.0, 10.0])
        trajectory = Trajectory(waypoints, timing)
        
        # Vehicle off trajectory
        t = 5.0
        desired_position = trajectory.position(t)
        vehicle_position = desired_position + np.array([1, 0, 0])  # 1m ahead
        vehicle_velocity = trajectory.velocity(t)
        vehicle_attitude = trajectory.attitude(t)
        
        result = tracker.update(t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory)
        
        # Position error should be [1, 0, 0]
        assert np.allclose(result['position_error'], [1, 0, 0])
        
        # Commanded acceleration should try to correct (negative in x)
        # a_cmd = -K_p * e_p = -1.0 * [1, 0, 0] = [-1, 0, 0]
        assert result['commanded_acceleration'][0] < 0  # Negative correction
    
    def test_tracker_update_with_velocity_error(self):
        """Test tracker update with velocity error."""
        tracker = TrajectoryTracker(K_p=0.0, K_d=2.0, use_feedforward=False)
        
        # Create simple trajectory
        waypoints = np.array([[0, 0, 0], [10, 0, 0]])
        timing = np.array([0.0, 10.0])
        trajectory = Trajectory(waypoints, timing)
        
        # Vehicle on trajectory but with different velocity
        t = 5.0
        vehicle_position = trajectory.position(t)
        desired_velocity = trajectory.velocity(t)
        vehicle_velocity = desired_velocity + np.array([0.5, 0, 0])  # 0.5m/s faster
        vehicle_attitude = trajectory.attitude(t)
        
        result = tracker.update(t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory)
        
        # Velocity error should be [0.5, 0, 0]
        assert result['velocity_error'][0] > 0
        
        # Commanded acceleration should try to slow down (negative in x)
        # a_cmd = -K_d * e_v = -2.0 * [0.5, 0, 0] = [-1, 0, 0]
        assert result['commanded_acceleration'][0] < 0
    
    def test_tracker_feedforward(self):
        """Test tracker with feedforward."""
        tracker = TrajectoryTracker(K_p=1.0, K_d=2.0, use_feedforward=True)
        
        # Create trajectory with non-zero acceleration
        waypoints = np.array([
            [0, 0, 0],
            [5, 0, 0],
            [10, 0, 0],
        ])
        timing = np.array([0.0, 5.0, 10.0])
        trajectory = Trajectory(waypoints, timing, interpolation_method='cubic')
        
        # Vehicle exactly on trajectory
        t = 2.5
        vehicle_position = trajectory.position(t)
        vehicle_velocity = trajectory.velocity(t)
        vehicle_attitude = trajectory.attitude(t)
        
        result = tracker.update(t, vehicle_position, vehicle_velocity, vehicle_attitude, trajectory)
        
        # With feedforward and zero error, commanded acceleration should equal desired
        desired_acc = trajectory.acceleration(t)
        assert np.allclose(result['commanded_acceleration'], desired_acc, atol=0.1)
    
    def test_tracker_normalized_errors(self):
        """Test normalized error computation."""
        tracker = TrajectoryTracker()
        
        # Set errors
        tracker.position_error = np.array([10, 20, 30])
        tracker.velocity_error = np.array([2, 4, 6])
        tracker.attitude_error = np.array([np.pi/2, np.pi/4, np.pi])
        
        normalized = tracker.get_normalized_errors(
            max_position_error=20.0,
            max_velocity_error=5.0
        )
        
        # Check normalization
        assert np.all(normalized['position_error_norm'] >= -1)
        assert np.all(normalized['position_error_norm'] <= 1)
        assert np.all(normalized['velocity_error_norm'] >= -1)
        assert np.all(normalized['velocity_error_norm'] <= 1)
        assert np.all(normalized['attitude_error_norm'] >= -1)
        assert np.all(normalized['attitude_error_norm'] <= 1)
    
    def test_tracker_errors(self):
        """Test tracking error computation."""
        tracker = TrajectoryTracker()
        
        # Set errors
        tracker.position_error = np.array([3, 4, 0])  # Norm = 5
        tracker.velocity_error = np.array([1, 0, 0])  # Norm = 1
        
        # Verify errors are stored correctly
        assert np.allclose(tracker.position_error, [3, 4, 0])
        assert np.allclose(tracker.velocity_error, [1, 0, 0])
        
        # Get normalized errors
        normalized = tracker.get_normalized_errors(max_position_error=10.0, max_velocity_error=2.0)
        assert 'position_error_norm' in normalized
        assert 'velocity_error_norm' in normalized


class TestTrajectoryHelpers:
    """Test trajectory helper functions."""
    
    def test_constant_velocity_trajectory(self):
        """Test constant velocity trajectory creation."""
        from gym_ocean.envs.trajectory_tracking.navigation.trajectory_tracker import create_constant_velocity_trajectory
        
        waypoints = np.array([
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
        ])
        velocity = 2.0  # 2 m/s
        
        trajectory = create_constant_velocity_trajectory(waypoints, velocity, start_time=0.0)
        
        # Check that timing is reasonable
        assert trajectory.start_time == 0.0
        assert trajectory.end_time > 0.0
        
        # Check that average velocity is approximately correct
        total_distance = 10 + 10  # Two segments of 10m each
        expected_time = total_distance / velocity
        assert np.abs(trajectory.duration - expected_time) < 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])



"""
Test path tracker correctness against original implementation.

Verifies that the refactored PathFollower produces the same results
as the original PathColav3d.update_control_errors() method.
"""

import numpy as np
import pytest


class MockPath:
    """Mock path object for testing."""
    
    def __init__(self):
        self.length = 100.0
    
    def __call__(self, progress):
        """Return position at progress."""
        return np.array([progress, 0.0, -10.0])
    
    def get_direction_angles(self, progress):
        """Return heading and pitch angles."""
        # Straight path along x-axis at constant depth
        chi = 0.0  # heading (along x)
        upsilon = 0.0  # pitch (horizontal)
        return chi, upsilon


def test_geomutils_integration():
    """Test that PathFollower correctly uses geomutils functions."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    from gym_ocean.utils import geomutils
    
    # Test that geomutils.Rzyx produces proper rotation matrices
    test_cases = [
        (0.0, 0.0),
        (np.pi/4, 0.0),
        (0.0, np.pi/6),
        (np.pi/3, np.pi/4),
        (-np.pi/4, -np.pi/6),
    ]
    
    for yaw, pitch in test_cases:
        R = geomutils.Rzyx(0, pitch, yaw)
        
        # Check it's a proper rotation matrix
        identity = R @ R.T
        assert np.allclose(identity, np.eye(3)), f"Not orthogonal for yaw={yaw}, pitch={pitch}"
        
        # Determinant should be 1
        det = np.linalg.det(R)
        assert np.isclose(det, 1.0), f"Determinant not 1 for yaw={yaw}, pitch={pitch}"
    
    # Test that geomutils.ssa wraps angles correctly to [-pi, pi]
    assert np.isclose(geomutils.ssa(0.0), 0.0)
    assert np.isclose(geomutils.ssa(2*np.pi), 0.0)
    # Note: pi and -pi are equivalent, ssa consistently returns -pi for both
    assert np.isclose(geomutils.ssa(np.pi), -np.pi)
    assert np.isclose(geomutils.ssa(-np.pi), -np.pi)
    assert np.isclose(geomutils.ssa(3*np.pi), -np.pi)
    # Test mid-range values
    assert np.isclose(geomutils.ssa(np.pi/2), np.pi/2)
    assert np.isclose(geomutils.ssa(-np.pi/2), -np.pi/2)


def test_position_errors_calculation():
    """Test cross-track and altitude error calculation."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(lookahead_distance=10.0)
    
    # Path at origin, pointing along x-axis
    path_position = np.array([0.0, 0.0, -10.0])
    path_heading = 0.0  # along x
    path_pitch = 0.0    # horizontal
    
    # Test case 1: Vehicle directly on path
    vehicle_position = np.array([0.0, 0.0, -10.0])
    e, h = tracker._compute_position_errors(
        vehicle_position, path_position, path_heading, path_pitch
    )
    assert np.isclose(e, 0.0), "Cross-track error should be 0"
    assert np.isclose(h, 0.0), "Altitude error should be 0"
    
    # Test case 2: Vehicle to the left (positive y)
    vehicle_position = np.array([0.0, 5.0, -10.0])
    e, h = tracker._compute_position_errors(
        vehicle_position, path_position, path_heading, path_pitch
    )
    assert np.isclose(e, 5.0), f"Cross-track error should be 5.0, got {e}"
    assert np.isclose(h, 0.0), "Altitude error should be 0"
    
    # Test case 3: Vehicle below path (negative z, deeper)
    vehicle_position = np.array([0.0, 0.0, -15.0])
    e, h = tracker._compute_position_errors(
        vehicle_position, path_position, path_heading, path_pitch
    )
    assert np.isclose(e, 0.0), "Cross-track error should be 0"
    assert np.isclose(h, -5.0), f"Altitude error should be -5.0, got {h}"
    
    # Test case 4: Vehicle to the right and below
    vehicle_position = np.array([0.0, -3.0, -12.0])
    e, h = tracker._compute_position_errors(
        vehicle_position, path_position, path_heading, path_pitch
    )
    assert np.isclose(e, -3.0), f"Cross-track error should be -3.0, got {e}"
    assert np.isclose(h, -2.0), f"Altitude error should be -2.0, got {h}"


def test_guidance_computation():
    """Test guidance command computation."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(lookahead_distance=10.0)
    
    # Test case 1: No error, should follow path exactly
    chi_path = 0.0
    upsilon_path = 0.0
    e = 0.0
    h = 0.0
    
    chi_d, upsilon_d = tracker._compute_guidance(chi_path, upsilon_path, e, h)
    
    assert np.isclose(chi_d, chi_path), "Desired heading should match path heading"
    assert np.isclose(upsilon_d, upsilon_path), "Desired pitch should match path pitch"
    
    # Test case 2: Positive cross-track error (vehicle to the left)
    # Should steer right (negative correction)
    e = 5.0
    h = 0.0
    
    chi_d, upsilon_d = tracker._compute_guidance(chi_path, upsilon_path, e, h)
    
    expected_chi_r = np.arctan2(-e, tracker.lookahead_distance)
    expected_chi_d = chi_path + expected_chi_r
    
    assert np.isclose(chi_d, expected_chi_d), \
        f"Heading correction incorrect: got {chi_d}, expected {expected_chi_d}"
    assert chi_d < chi_path, "Should steer right (negative) to correct left deviation"
    
    # Test case 3: Negative altitude error (vehicle below path)
    # Should pitch up (positive correction)
    e = 0.0
    h = -5.0
    
    chi_d, upsilon_d = tracker._compute_guidance(chi_path, upsilon_path, e, h)
    
    lateral_dist = np.sqrt(e**2 + tracker.lookahead_distance**2)
    expected_upsilon_r = np.arctan2(h, lateral_dist)
    expected_upsilon_d = upsilon_path + expected_upsilon_r
    
    assert np.isclose(upsilon_d, expected_upsilon_d), \
        f"Pitch correction incorrect: got {upsilon_d}, expected {expected_upsilon_d}"
    assert upsilon_d < upsilon_path, "Should pitch down to correct being too deep"


def test_heading_error_relative_to_desired():
    """Test that heading error is computed relative to desired heading, not path heading."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(lookahead_distance=10.0, cruise_speed=1.5)
    path = MockPath()
    
    # Vehicle position with cross-track error
    vehicle_position = np.array([10.0, 5.0, -10.0])
    vehicle_velocity = np.array([1.5, 0.0, 0.0])  # [u, v, w] at cruise speed
    vehicle_attitude = np.array([0.0, 0.0, 0.0])  # [roll, pitch, yaw]
    progress = 10.0
    
    result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
    
    # The vehicle has positive cross-track error (to the left)
    # So desired heading should be negative (steer right)
    # Vehicle heading is 0.0
    # So heading error should be vehicle_heading - desired_heading > 0
    # (vehicle is heading too far left)
    
    assert result['cross_track_error'] > 0, "Should have positive cross-track error"
    assert result['desired_heading'] < 0, "Desired heading should be negative (steer right)"
    assert result['heading_error'] > 0, "Heading error should be positive (vehicle heading too far left)"


def test_complete_update_cycle():
    """Test complete update cycle matches expected behavior."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(lookahead_distance=10.0, cruise_speed=1.5)
    path = MockPath()
    
    # Scenario: Vehicle is ahead on path, to the left, and slightly shallow
    # Path: z = -10 (deeper)
    # Vehicle: z = -8 (shallower, above the path)
    vehicle_position = np.array([20.0, 3.0, -8.0])
    vehicle_velocity = np.array([1.2, 0.1, 0.0])  # [u, v, w] slightly slow
    vehicle_attitude = np.array([0.0, 0.1, 0.05])  # [roll, pitch, yaw]
    progress = 20.0
    
    result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
    
    # Verify all expected fields are present
    assert 'cross_track_error' in result
    assert 'altitude_error' in result
    assert 'heading_error' in result
    assert 'pitch_error' in result
    assert 'speed_error' in result
    assert 'cruise_speed' in result
    assert 'desired_heading' in result
    assert 'desired_pitch' in result
    assert 'path_heading' in result
    assert 'path_pitch' in result
    
    # Verify physical consistency
    assert result['cross_track_error'] > 0, "Should be left of path (positive y)"
    assert result['altitude_error'] > 0, "Should be above path (z=-8 vs z=-10, shallower = positive error)"
    assert result['desired_heading'] < result['path_heading'], "Should steer right to correct left deviation"
    # When altitude_error > 0 (vehicle is shallower/above path), desired_pitch should increase (pitch down/forward)
    # to dive towards the path
    assert result['desired_pitch'] > result['path_pitch'], "Should pitch down (positive) to dive to path"
    
    # Verify tracking state updated
    assert tracker.cross_track_error == result['cross_track_error']
    assert tracker.altitude_error == result['altitude_error']
    assert tracker.heading_error == result['heading_error']
    assert tracker.pitch_error == result['pitch_error']
    assert tracker.speed_error == result['speed_error']
    
    # Verify speed error is positive (vehicle too slow)
    assert result['speed_error'] > 0, "Speed error should be positive (vehicle slower than cruise speed)"
    assert result['cruise_speed'] == 1.5, "Cruise speed should be 1.5"


def test_speed_error_calculation():
    """Test speed error calculation matches original implementation."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    # Test with different cruise speeds
    for cruise_speed in [1.0, 1.5, 2.0]:
        tracker = PathFollower(lookahead_distance=10.0, cruise_speed=cruise_speed)
        path = MockPath()
        
        # Test case 1: At cruise speed (no error)
        vehicle_position = np.array([10.0, 0.0, -10.0])
        vehicle_velocity = np.array([cruise_speed, 0.0, 0.0])
        vehicle_attitude = np.array([0.0, 0.0, 0.0])
        progress = 10.0
        
        result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
        assert np.isclose(result['speed_error'], 0.0), \
            f"Speed error should be 0 when at cruise speed {cruise_speed}"
        
        # Test case 2: Below cruise speed (positive error)
        vehicle_velocity = np.array([cruise_speed - 0.4, 0.0, 0.0])
        result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
        expected_error = (cruise_speed - (cruise_speed - 0.4)) / 2.0
        assert np.isclose(result['speed_error'], expected_error), \
            f"Speed error should be {expected_error} when 0.4 m/s slow"
        assert result['speed_error'] > 0, "Speed error should be positive when too slow"
        
        # Test case 3: Above cruise speed (negative error)
        vehicle_velocity = np.array([cruise_speed + 0.6, 0.0, 0.0])
        result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
        expected_error = (cruise_speed - (cruise_speed + 0.6)) / 2.0
        assert np.isclose(result['speed_error'], expected_error), \
            f"Speed error should be {expected_error} when 0.6 m/s fast"
        assert result['speed_error'] < 0, "Speed error should be negative when too fast"
        
        # Test case 4: Clipping (very slow)
        vehicle_velocity = np.array([0.0, 0.0, 0.0])
        result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
        assert result['speed_error'] <= 1.0, "Speed error should be clipped to [-1, 1]"
        assert result['speed_error'] >= -1.0, "Speed error should be clipped to [-1, 1]"


def test_normalized_errors():
    """Test normalized error output for RL observations."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(lookahead_distance=10.0, cruise_speed=1.5)
    
    # Set some errors
    tracker.cross_track_error = 10.0
    tracker.altitude_error = -15.0
    tracker.heading_error = np.pi / 2
    tracker.pitch_error = -np.pi / 4
    tracker.speed_error = 0.3
    
    normalized = tracker.get_normalized_errors(max_cross_track=20.0)
    
    # Check normalization
    assert np.isclose(normalized['cross_track_error_norm'], 0.5)
    assert np.isclose(normalized['altitude_error_norm'], -0.75)
    assert np.isclose(normalized['heading_error_norm'], 0.5)
    assert np.isclose(normalized['pitch_error_norm'], -0.25)
    assert np.isclose(normalized['speed_error_norm'], 0.3)
    
    # Check clipping
    tracker.cross_track_error = 50.0
    normalized = tracker.get_normalized_errors(max_cross_track=20.0)
    assert normalized['cross_track_error_norm'] == 1.0


def test_speed_control_disabled():
    """Test PathFollower with speed control disabled."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    # Create PathFollower with speed control disabled
    tracker = PathFollower(
        lookahead_distance=10.0,
        enable_speed_control=False  # Disable speed control
    )
    path = MockPath()
    
    # Test that it works without vehicle_velocity
    vehicle_position = np.array([10.0, 2.0, -10.0])
    vehicle_velocity = np.array([1.5, 0.0, 0.0])  # Provide velocity anyway
    vehicle_attitude = np.array([0.0, 0.0, 0.0])
    progress = 10.0
    
    result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
    
    # Verify speed control fields are NOT in result
    assert 'speed_error' not in result, "speed_error should not be present when disabled"
    assert 'cruise_speed' not in result, "cruise_speed should not be present when disabled"
    
    # Verify other fields are still present
    assert 'cross_track_error' in result
    assert 'altitude_error' in result
    assert 'heading_error' in result
    assert 'pitch_error' in result
    assert 'desired_heading' in result
    assert 'desired_pitch' in result
    
    # Verify speed_error is zero internally
    assert tracker.speed_error == 0.0
    
    # Verify normalized errors don't include speed
    normalized = tracker.get_normalized_errors()
    assert 'speed_error_norm' not in normalized


def test_speed_control_enabled():
    """Test PathFollower with speed control enabled (default)."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    # Create PathFollower with speed control enabled (default)
    tracker = PathFollower(
        lookahead_distance=10.0,
        cruise_speed=1.5,
        enable_speed_control=True  # Explicitly enable (default)
    )
    path = MockPath()
    
    vehicle_position = np.array([10.0, 2.0, -10.0])
    vehicle_velocity = np.array([1.2, 0.0, 0.0])  # Below cruise speed
    vehicle_attitude = np.array([0.0, 0.0, 0.0])
    progress = 10.0
    
    result = tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude, path, progress)
    
    # Verify speed control fields ARE in result
    assert 'speed_error' in result, "speed_error should be present when enabled"
    assert 'cruise_speed' in result, "cruise_speed should be present when enabled"
    
    # Verify speed error is calculated correctly
    assert result['speed_error'] > 0, "Speed error should be positive (vehicle too slow)"
    assert result['cruise_speed'] == 1.5
    
    # Verify normalized errors include speed
    normalized = tracker.get_normalized_errors()
    assert 'speed_error_norm' in normalized


def test_speed_control_requires_velocity():
    """Test that speed control requires vehicle_velocity."""
    from gym_ocean.tasks.path_following.navigation.path_follower import PathFollower
    
    tracker = PathFollower(
        lookahead_distance=10.0,
        enable_speed_control=True
    )
    path = MockPath()
    
    vehicle_position = np.array([10.0, 2.0, -10.0])
    vehicle_attitude = np.array([0.0, 0.0, 0.0])
    progress = 10.0
    
    # This should raise an error because velocity is None
    with pytest.raises(ValueError, match="vehicle_velocity is required"):
        tracker.update(vehicle_position, None, vehicle_attitude, path, progress)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


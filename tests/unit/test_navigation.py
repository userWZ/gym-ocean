"""
Unit tests for navigation components.
"""

import pytest
import numpy as np


class TestPathFollower:
    """Test PathFollower class."""
    
    def test_initialization(self):
        """Test path tracker initialization."""
        from gym_ocean.tasks.path_following.navigation import PathFollower
        
        tracker = PathFollower(lookahead_distance=15.0)
        
        assert tracker.lookahead_distance == 15.0
        assert tracker.progress == 0.0
        assert tracker.cross_track_error == 0.0
    
    def test_reset(self, path_follower):
        """Test reset functionality."""
        # Modify state
        path_follower.progress = 50.0
        path_follower.cross_track_error = 10.0
        
        # Reset
        path_follower.reset()
        
        assert path_follower.progress == 0.0
        assert path_follower.cross_track_error == 0.0
    
    def test_error_normalization(self, path_follower):
        """Test error normalization."""
        # Set some errors
        path_follower.cross_track_error = 10.0
        path_follower.heading_error = np.pi / 4
        
        errors = path_follower.get_normalized_errors(max_cross_track=20.0)
        
        assert 'cross_track_error_norm' in errors
        assert 'heading_error_norm' in errors
        assert -1 <= errors['cross_track_error_norm'] <= 1
        assert -1 <= errors['heading_error_norm'] <= 1


class TestWaypointManager:
    """Test WaypointManager class."""
    
    def test_initialization(self, sample_waypoints):
        """Test waypoint manager initialization."""
        from gym_ocean.tasks.path_following.navigation import WaypointManager
        
        manager = WaypointManager(sample_waypoints, acceptance_radius=5.0)
        
        assert manager.n_waypoints == 3
        assert manager.current_waypoint_index == 0
        assert manager.acceptance_radius == 5.0
    
    def test_waypoint_reaching(self, waypoint_manager):
        """Test waypoint reaching detection."""
        # Start far from waypoint
        vehicle_pos = np.array([100, 100, -10])
        info = waypoint_manager.update(vehicle_pos)
        
        assert info['current_waypoint'] == 0
        assert info['waypoints_passed'] == 0
        
        # Move near first waypoint
        vehicle_pos = np.array([2, 0, -10])
        info = waypoint_manager.update(vehicle_pos)
        
        assert info['waypoints_passed'] == 1
        assert info['current_waypoint'] == 1
    
    def test_get_current_waypoint(self, waypoint_manager):
        """Test getting current waypoint."""
        waypoint = waypoint_manager.get_current_waypoint()
        
        assert waypoint is not None
        assert waypoint.shape == (3,)
        np.testing.assert_array_equal(waypoint, waypoint_manager.waypoints[0])
    
    def test_goal_distance(self, waypoint_manager):
        """Test distance to goal calculation."""
        vehicle_pos = np.array([0, 0, -10])
        distance = waypoint_manager.get_distance_to_goal(vehicle_pos)
        
        assert distance > 0
        # Should be distance to last waypoint
        expected_distance = np.linalg.norm(vehicle_pos - waypoint_manager.waypoints[-1])
        np.testing.assert_almost_equal(distance, expected_distance)
    
    def test_completion(self, waypoint_manager):
        """Test completion detection."""
        # Move through all waypoints
        for wp in waypoint_manager.waypoints:
            waypoint_manager.update(wp)
        
        info = waypoint_manager.update(waypoint_manager.waypoints[-1])
        
        assert info['all_reached'] == True
        assert info['completion_ratio'] == 1.0


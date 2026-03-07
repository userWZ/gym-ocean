"""
Unit tests for navigation components.
"""

import pytest
import numpy as np


class TestPathFollower:
    """Test PathFollower class."""
    
    def test_initialization(self):
        """Test path tracker initialization."""
        from gym_ocean.envs.components.navigation import PathFollower
        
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



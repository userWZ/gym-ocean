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

    def test_error_snapshot_returns_raw_values(self, path_follower):
        """测试误差快照返回原始物理值。"""
        # Set some errors
        path_follower.cross_track_error = 10.0
        path_follower.heading_error = np.pi / 4

        errors = path_follower.get_errors()

        assert errors["cross_track_error"] == pytest.approx(10.0)
        assert errors["heading_error"] == pytest.approx(np.pi / 4)

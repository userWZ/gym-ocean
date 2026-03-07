"""
Unit tests for Trajectory module.
"""

import numpy as np
import pytest

from gym_ocean.envs.components.generation import Trajectory


def _make_straight_trajectory(v=1.0, duration=10.0):
    """匀速直线轨迹：p(t) = [v*t, 0, 0]。"""
    return Trajectory(
        pos_fn=lambda t: np.array([v * t, 0.0, 0.0]),
        vel_fn=lambda t: np.array([v, 0.0, 0.0]),
        acc_fn=lambda t: np.zeros(3),
        duration=duration,
    )


def _make_diagonal_trajectory(duration=10.0):
    """45° 对角线轨迹：p(t) = [t, t, 0]。"""
    return Trajectory(
        pos_fn=lambda t: np.array([t, t, 0.0]),
        vel_fn=lambda t: np.array([1.0, 1.0, 0.0]),
        acc_fn=lambda t: np.zeros(3),
        duration=duration,
    )


class TestTrajectory:
    """Test Trajectory class."""

    def test_basic_properties(self):
        traj = _make_straight_trajectory(v=1.0, duration=10.0)
        assert traj.duration == 10.0
        assert traj.start_time == 0.0
        assert traj.end_time == 10.0

    def test_position(self):
        traj = _make_straight_trajectory(v=1.0, duration=10.0)
        assert np.allclose(traj.position(0.0), [0, 0, 0])
        assert np.allclose(traj.position(5.0), [5, 0, 0])
        assert np.allclose(traj.position(10.0), [10, 0, 0])

    def test_callable(self):
        traj = _make_straight_trajectory()
        assert np.allclose(traj(5.0), traj.position(5.0))

    def test_velocity(self):
        traj = _make_straight_trajectory(v=2.0)
        v = traj.velocity(5.0)
        assert np.allclose(v, [2, 0, 0])

    def test_acceleration(self):
        traj = Trajectory(
            pos_fn=lambda t: np.array([t, 0.5 * t**2, 0.0]),
            vel_fn=lambda t: np.array([1.0, t, 0.0]),
            acc_fn=lambda t: np.array([0.0, 1.0, 0.0]),
            duration=10.0,
        )
        assert np.allclose(traj.acceleration(5.0), [0, 1, 0])

    def test_attitude(self):
        traj = _make_diagonal_trajectory()
        att = traj.attitude(5.0)
        assert np.abs(att[2] - np.pi / 4) < 0.01
        assert np.abs(att[1]) < 0.01

    def test_completion(self):
        traj = _make_straight_trajectory(duration=10.0)
        assert not traj.is_complete(0.0)
        assert not traj.is_complete(5.0)
        assert traj.is_complete(10.0)
        assert traj.is_complete(15.0)

    def test_length(self):
        traj = _make_straight_trajectory(v=1.0, duration=10.0)
        assert abs(traj.length - 10.0) < 0.1

    def test_sample(self):
        traj = _make_straight_trajectory()
        pts = traj.sample(50)
        assert pts.shape == (50, 3)
        assert np.allclose(pts[0], traj.position(0))
        assert np.allclose(pts[-1], traj.position(traj.duration))

    def test_direction_angles(self):
        traj = _make_diagonal_trajectory()
        az, el = traj.get_direction_angles(5.0)
        assert abs(az - np.pi / 4) < 0.01
        assert abs(el) < 0.01

    def test_clip_beyond_duration(self):
        traj = _make_straight_trajectory(v=1.0, duration=10.0)
        p_end = traj.position(10.0)
        p_beyond = traj.position(100.0)
        assert np.allclose(p_end, p_beyond)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""
TerminationTracker 碰撞归因顺序测试。

验证海床碰撞优先于通用 collided 标志被正确归因。
"""

import pytest

from gym_ocean.envs.components.safety.termination_tracker import (
    TerminationReason,
    TerminationTracker,
)


@pytest.fixture
def tracker():
    t = TerminationTracker(verbose=False)
    t.reset()
    return t


def _state(collided=False, seafloor=False):
    return {
        'collided': collided,
        'seafloor_collision': seafloor,
        'closest_obstacle_distance': 0.0 if collided else float('inf'),
        'seafloor_clearance': 0.0 if seafloor else float('inf'),
        'position': [0.0, 0.0, -10.0],
    }


class TestCollisionAttribution:
    def test_no_collision(self, tracker):
        assert tracker.check_collision(_state()) is False

    def test_obstacle_only(self, tracker):
        assert tracker.check_collision(_state(collided=True)) is True
        info = tracker.get_termination_info()
        assert info.reason == TerminationReason.COLLISION_OBSTACLE

    def test_seafloor_only(self, tracker):
        assert tracker.check_collision(_state(seafloor=True)) is True
        info = tracker.get_termination_info()
        assert info.reason == TerminationReason.COLLISION_SEAFLOOR

    def test_seafloor_priority_when_both(self, tracker):
        """CollisionDetector 在海床碰撞时同时置 collided=True 和 seafloor_collision=True，
        tracker 应将其归因为 COLLISION_SEAFLOOR 而非 COLLISION_OBSTACLE。"""
        assert tracker.check_collision(_state(collided=True, seafloor=True)) is True
        info = tracker.get_termination_info()
        assert info.reason == TerminationReason.COLLISION_SEAFLOOR

    def test_already_terminated_returns_cached(self, tracker):
        """已终止时再次调用应返回缓存结果。"""
        tracker.check_collision(_state(collided=True))
        result = tracker.check_collision(_state())
        assert result is True

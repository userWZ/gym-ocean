"""
PathFollowing 任务初始化约束的单元测试。
"""

import numpy as np
import pytest

from gym_ocean.config import Config, EnvironsConfig, PathFollowingTaskConfig
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.environment import EnvironsGenerator


@pytest.mark.unit
def test_cross_track_error_parameter():
    """测试 max_cross_track_error 参数设置。"""
    env = PathFollowingEnv()
    assert env._max_cross_track_error > 0
    env.close()

    task_cfg = PathFollowingTaskConfig(max_cross_track_error=20.0)
    config = Config(task_config=task_cfg)
    env = PathFollowingEnv(env_config=config)
    assert env._max_cross_track_error == 20.0
    env.close()


@pytest.mark.unit
def test_path_following_does_not_truncate_on_low_cumulative_reward():
    """核心环境不再使用 low_reward 截断，避免训练早期被奖励尺度误杀。"""
    env = PathFollowingEnv()
    try:
        env.reset(seed=0)
        env.cumulative_reward = -1_000_000.0
        env.step_count = 1

        assert not env._check_base_truncation(  # noqa: SLF001
            {
                "collided": False,
                "seafloor_collision": False,
            }
        )
    finally:
        env.close()


@pytest.mark.unit
def test_success_requires_progress_complete_and_goal_distance():
    """路径投影到末端但真实未进终点半径时，不应判 success。"""
    env = PathFollowingEnv()
    try:
        env.reset(seed=0)
        base_state = {
            "progress_complete": True,
            "progress": env.path.length,
            "progress_ratio": 1.0,
            "path_length": env.path.length,
            "cross_track_error": 0.0,
            "altitude_error": 0.0,
            "collided": False,
            "seafloor_collision": False,
            "attitude": np.zeros(3),
        }

        far_state = {**base_state, "goal_distance": env._goal_threshold + 10.0}
        assert not env._is_terminated(far_state)
        assert not env.termination_tracker.get_termination_info().success

        env.termination_tracker.reset()
        near_state = {**base_state, "goal_distance": env._goal_threshold}
        assert env._is_terminated(near_state)
        assert env.termination_tracker.get_termination_info().success
    finally:
        env.close()


@pytest.mark.unit
def test_success_is_blocked_by_hard_safety_failure():
    """即使到达终点，碰撞或越过 hard cross-track 边界也不能被标成成功。"""
    env = PathFollowingEnv()
    try:
        env.reset(seed=0)
        state = {
            "progress_complete": True,
            "goal_distance": 0.0,
            "progress": env.path.length,
            "progress_ratio": 1.0,
            "path_length": env.path.length,
            "cross_track_error": env._max_cross_track_error + 1.0,
            "altitude_error": 0.0,
            "collided": False,
            "seafloor_collision": False,
            "attitude": np.zeros(3),
        }

        assert not env._is_terminated(state)
        assert not env.termination_tracker.get_termination_info().success
    finally:
        env.close()


@pytest.mark.unit
def test_heading_deviation_no_longer_hard_truncates():
    """heading error 是 reward/观测信号，不再作为单步 hard truncation。"""
    env = PathFollowingEnv()
    try:
        env.reset(seed=0)
        env.step_count = 500
        state = {
            "cross_track_error": 0.0,
            "heading_error": np.pi,
            "collided": False,
            "seafloor_collision": False,
        }

        assert not env._is_truncated(state)
    finally:
        env.close()


@pytest.mark.unit
def test_environs_generator_creates_valid_world():
    """测试 EnvironsGenerator 能创建有效的世界配置。"""
    world = EnvironsConfig.create(terrain='flat', current='calm')

    generator = EnvironsGenerator()
    generated = generator.generate(world)

    assert generated.terrain is not None
    assert generated.current is not None
    assert generated.bounds is not None

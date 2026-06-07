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
def test_environs_generator_creates_valid_world():
    """测试 EnvironsGenerator 能创建有效的世界配置。"""
    world = EnvironsConfig.create(terrain='flat', current='calm')

    generator = EnvironsGenerator()
    generated = generator.generate(world)

    assert generated.terrain is not None
    assert generated.current is not None
    assert generated.bounds is not None

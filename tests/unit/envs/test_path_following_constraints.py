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
def test_path_following_trainability_presets_relax_min_reward():
    """训练验证用 PathFollowing 预设应避免过早 low_reward 截断。"""
    expected = {
        "path_following/default": -3000,
        "path_following/curriculum/beginner": -3000,
        "path_following/curriculum/intermediate": -3000,
        "path_following/curriculum/proficient": -3000,
        "path_following/curriculum/advanced": -5000,
        "path_following/curriculum/expert": -5000,
        "path_following/benchmarks/hard_current_obstacles": -5000,
    }

    for preset, min_reward in expected.items():
        config = Config.from_yaml(preset)
        assert config.min_reward == min_reward


@pytest.mark.unit
def test_environs_generator_creates_valid_world():
    """测试 EnvironsGenerator 能创建有效的世界配置。"""
    world = EnvironsConfig.create(terrain='flat', current='calm')

    generator = EnvironsGenerator()
    generated = generator.generate(world)

    assert generated.terrain is not None
    assert generated.current is not None
    assert generated.bounds is not None

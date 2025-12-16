"""
PathFollowing 任务初始化约束的单元测试。
"""

import numpy as np
import pytest

from gym_ocean.config import load_env_config
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import EnvironsConfig
from gym_ocean.environment import EnvironsGenerator


@pytest.mark.unit
def test_cross_track_error_parameter():
    """测试 max_cross_track_error 参数设置。"""
    # 测试默认值
    config = load_env_config(task='path_following')
    env = PathFollowingEnv(env_config=config)
    assert env._max_cross_track_error > 0
    env.close()
    
    # 测试自定义值 (使用 task_config)
    config = load_env_config(task='path_following', task_config={'max_cross_track_error': 20.0})
    env = PathFollowingEnv(env_config=config)
    assert env._max_cross_track_error == 20.0
    env.close()


# 注意：reward_weights 不再在初始化时校验
# 无效的权重值会在运行时通过 NaN/Inf 传播体现


@pytest.mark.unit
def test_environs_generator_creates_valid_world():
    """测试 EnvironsGenerator 能创建有效的世界配置。"""
    # EnvironsConfig 现在只包含海洋环境配置（地形、洋流、边界）
    # 路径和障碍物已移至 TaskConfig
    world = EnvironsConfig.create(
        terrain='flat',
        ocean='calm',
    )

    generator = EnvironsGenerator()
    generated = generator.generate(world)
    
    # 验证生成了有效的世界
    # 注意：EnvironsGenerator 只生成地形和洋流，路径和障碍物由任务层生成
    assert generated.terrain is not None
    assert generated.current is not None
    assert generated.bounds is not None

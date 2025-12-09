"""
PathFollowing 任务初始化约束的单元测试。
"""

import numpy as np
import pytest

from gym_ocean.config import load_env_config
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.world import WorldConfig
from gym_ocean.envs.world.world_generator import WorldGenerator


@pytest.mark.unit
def test_invalid_cross_track_error_raises():
    """max_cross_track_error 必须为正值。"""
    config = load_env_config(task='path_following', task_config={'max_cross_track_error': 0.0})
    with pytest.raises(ValueError):
        PathFollowingEnv(env_config=config)


@pytest.mark.unit
def test_nonfinite_reward_weight_raises():
    """奖励权重必须是有限值。"""
    config = load_env_config(task='path_following', reward_weights={'progress': np.inf})
    with pytest.raises(ValueError):
        PathFollowingEnv(env_config=config)


@pytest.mark.unit
def test_initial_state_overlap_obstacle_raises():
    """初始位姿与障碍物重叠应触发校验错误。"""
    world = WorldConfig.create(
        path={
            'type': 'waypoints',
            'waypoints': [
                [0, 0, -10],
                [20, 0, -10],
                [40, 0, -10],
                [60, 0, -10],
            ],
        },
        obstacles={'custom_obstacles': [{'position': [0, 0, -10], 'radius': 2.0}]},
        terrain='flat',
    )

    generator = WorldGenerator()
    with pytest.raises(ValueError):
        generator.generate(world)

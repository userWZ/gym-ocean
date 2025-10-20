"""
Intermediate scenario: Path following with static obstacles.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.obstacle3d import Obstacle


class IntermediateScenario(BaseScenario):
    """
    中级场景：在路径上添加障碍物
    """

    # 场景元数据
    name = "intermediate"
    category = "training"
    description = "Path following with static obstacles"
    difficulty = 2

    def generate(self) -> ScenarioConfig:
        """
        生成中级场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        config = self.create_basic_scenario()

        # 在路径中点添加一个障碍物
        rad = np.random.uniform(4, 10)
        pos = config.path(config.path.length/2)
        config.obstacles.append(Obstacle(radius=rad, position=pos))

        # 在路径的1/3到2/3段添加多个障碍物
        self.add_obstacles_on_path(config, self.n_int_obstacles)

        return config
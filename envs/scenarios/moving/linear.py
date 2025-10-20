"""
Linear moving obstacles scenario.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.obstacle3d import Obstacle


class LinearMovingScenario(BaseScenario):
    """
    线性移动障碍物场景
    """

    # 场景元数据
    name = "moving_linear"
    category = "moving"
    description = "Obstacles moving in straight lines"
    difficulty = 3

    def generate(self) -> ScenarioConfig:
        """
        生成线性移动障碍物场景

        Returns:
            ScenarioConfig: 场景配置对象
        """
        config = self.create_basic_scenario()

        # 添加多个线性移动障碍物
        for i in range(5):
            # 随机位置
            position = np.random.rand(3) * 50 - 25
            position[2] = -np.random.uniform(10, 40)  # 深度

            # 随机线性速度
            velocity = np.random.randn(3) * 0.5
            velocity[2] = 0  # 保持深度不变

            obstacle = Obstacle(
                radius=np.random.uniform(4, 8),
                position=position
            )
            # Store velocity in metadata for potential future use
            obstacle.velocity = velocity
            config.obstacles.append(obstacle)

        return config
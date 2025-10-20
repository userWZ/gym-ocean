"""
Advanced scenario: Many randomly distributed obstacles.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.obstacle3d import Obstacle


class AdvancedScenario(BaseScenario):
    """
    高级场景：随机分布更多障碍物
    """

    # 场景元数据
    name = "advanced"
    category = "training"
    description = "Path following with many random obstacles"
    difficulty = 4

    def generate(self) -> ScenarioConfig:
        """
        生成高级场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        # 首先创建熟练场景的基础
        config = self.create_basic_scenario()

        # 在路径中点添加一个障碍物
        rad = np.random.uniform(4, 10)
        pos = config.path(config.path.length/2)
        config.obstacles.append(Obstacle(radius=rad, position=pos))

        # 在路径上添加障碍物
        self.add_obstacles_on_path(config, self.n_int_obstacles)

        # 添加熟练场景的障碍物
        lengths = np.random.uniform(config.path.length*1/3, config.path.length*2/3, self.n_pro_obstacles)
        n_checks = 0

        while len(config.obstacles) < self.n_pro_obstacles and n_checks < 1000:
            for l in lengths:
                obstacle_radius = np.random.uniform(low=4, high=10)
                obstacle_coords = config.path(l)
                obstacle = Obstacle(obstacle_radius, obstacle_coords)
                if self.check_object_overlap(obstacle, config.obstacles, config.path):
                    n_checks += 1
                    continue
                else:
                    config.obstacles.append(obstacle)

        # 随机放置额外的障碍物
        self.add_random_obstacles(config, self.n_adv_obstacles)

        return config
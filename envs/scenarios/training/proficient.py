"""
Proficient scenario: More obstacles with strategic placement.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.obstacle3d import Obstacle


class ProficientScenario(BaseScenario):
    """
    熟练场景：增加更多障碍物，提高难度
    """

    # 场景元数据
    name = "proficient"
    category = "training"
    description = "Path following with more obstacles"
    difficulty = 3

    def generate(self) -> ScenarioConfig:
        """
        生成熟练场景配置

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

        # 添加额外的障碍物
        lengths = np.random.uniform(config.path.length*1/3, config.path.length*2/3, self.n_pro_obstacles)
        n_checks = 0

        # 尝试放置更多障碍物，避免重叠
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

        if n_checks > 1:
            print(f"\t\tscenario_proficient() --> OVERLAP CHECK TRIGGERED {n_checks} TIMES")

        return config
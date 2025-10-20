"""
Expert scenario: Maximum difficulty with obstacles and ocean currents.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.obstacle3d import Obstacle
from gym_ocean.objects.current3d import Current


class ExpertScenario(BaseScenario):
    """
    专家场景：添加海流，最高难度
    """

    # 场景元数据
    name = "expert"
    category = "training"
    description = "Path following with obstacles and ocean currents"
    difficulty = 5

    def generate(self) -> ScenarioConfig:
        """
        生成专家场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        # 创建高级场景的基础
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

        # 添加随机海流
        config.current = Current(
            mu=0.2,
            Vmin=0.5,
            Vmax=1.0,
            Vc_init=np.random.uniform(0.5, 1),
            alpha_init=np.random.uniform(-np.pi, np.pi),
            beta_init=np.random.uniform(-np.pi/4, np.pi/4),
            t_step=self.step_size
        )
        config.penalize_control = 1.0

        return config
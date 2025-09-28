"""
Training scenarios with progressive difficulty levels.
"""

import numpy as np
from .base import BaseScenario, ScenarioConfig
from gym_ocean.objects.current3d import Current
from gym_ocean.objects.QPMI import QPMI, generate_random_waypoints
from gym_ocean.objects.obstacle3d import Obstacle


class TrainingScenarios(BaseScenario):
    """
    训练场景类，包含从初学者到专家的渐进难度场景
    """

    def scenario_beginner(self):
        """
        初学者场景：只有基本的路径跟踪，没有障碍物和海流

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.create_basic_scenario()
        return config

    def scenario_intermediate(self):
        """
        中级场景：在路径上添加障碍物

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_beginner()

        # 在路径中点添加一个障碍物
        rad = np.random.uniform(4, 10)
        pos = config.path(config.path.length/2)
        config.obstacles.append(Obstacle(radius=rad, position=pos))

        # 在路径的1/3到2/3段添加多个障碍物
        self.add_obstacles_on_path(config, self.n_int_obstacles)

        return config

    def scenario_proficient(self):
        """
        熟练场景：增加更多障碍物，提高难度

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_intermediate()
        lengths = np.random.uniform(config.path.length*1/3, config.path.length*2/3, self.n_pro_obstacles)
        print("")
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

    def scenario_advanced(self):
        """
        高级场景：随机分布更多障碍物

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_proficient()

        # 随机放置剩余的障碍物
        self.add_random_obstacles(config, self.n_adv_obstacles)

        return config

    def scenario_expert(self):
        """
        专家场景：添加海流，最高难度

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_advanced()

        # 添加随机海流
        config.current = Current(mu=0.2, Vmin=0.5, Vmax=1.0, Vc_init=np.random.uniform(0.5, 1),
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/4, np.pi/4),
                                t_step=self.step_size)
        config.penalize_control = 1.0

        return config
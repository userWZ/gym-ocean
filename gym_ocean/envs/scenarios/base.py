"""
Base scenario class and configuration.
"""

import numpy as np
from abc import ABC, abstractmethod


class ScenarioConfig:
    """
    场景配置类，包含场景生成所需的所有信息
    """
    def __init__(self):
        self.path = None              # 路径对象
        self.current = None           # 海流对象
        self.obstacles = []           # 障碍物列表
        self.initial_state = None     # 初始状态
        self.n_waypoints = None       # 航点数量
        self.penalize_control = 0.0   # 控制惩罚权重
        self.metadata = {}            # 场景元数据


class BaseScenario(ABC):
    """
    场景基类
    """

    # 场景元数据（子类应该覆盖这些属性）
    name = "base_scenario"
    category = "base"
    description = "Base scenario class"
    difficulty = 1  # 1-5 难度等级

    def __init__(self, config):
        """
        初始化场景

        Args:
            config: 环境配置字典
        """
        self.config = config
        self.step_size = config.get('step_size', 0.1)
        self.n_waypoints = config.get('n_waypoints', 5)

        # 障碍物数量配置
        self.n_int_obstacles = 5  # 中级场景障碍物
        self.n_pro_obstacles = 10  # 熟练场景障碍物
        self.n_adv_obstacles = 15  # 高级场景障碍物

    @abstractmethod
    def generate(self) -> ScenarioConfig:
        """
        生成场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        pass

    def check_object_overlap(self, new_obstacle, existing_obstacles, path):
        """
        检查新障碍物是否与已存在的障碍物或目标位置重叠

        Args:
            new_obstacle: 新障碍物对象
            existing_obstacles: 已存在的障碍物列表
            path: 路径对象

        Returns:
            bool: 是否重叠
        """
        # 检查是否与目标重叠
        if path and np.linalg.norm(path.get_endpoint() - new_obstacle.position) < new_obstacle.radius + 5:
            return True

        # 检查是否与已放置的障碍物重叠
        for obstacle in existing_obstacles:
            if np.linalg.norm(obstacle.position - new_obstacle.position) < new_obstacle.radius + obstacle.radius + 5:
                return True

        return False

    def create_basic_scenario(self):
        """
        创建基础场景，包含路径和初始状态

        Returns:
            ScenarioConfig: 基础场景配置
        """
        from ...objects.QPMI import QPMI, generate_random_waypoints
        from ...objects.current3d import Current

        config = ScenarioConfig()

        # 生成随机航点
        waypoints = generate_random_waypoints(self.n_waypoints)

        # 创建路径
        config.path = QPMI(waypoints)

        # 创建零洋流（无洋流影响）
        config.current = Current(
            mu=0.0,
            Vmin=0.0,
            Vmax=0.0,
            Vc_init=0.0,
            alpha_init=0.0,
            beta_init=0.0,
            t_step=self.step_size
        )

        # 设置初始状态
        config.initial_state = np.zeros(12)
        config.initial_state[0:3] = waypoints[0]  # 起始位置为第一个航点
        config.initial_state[6] = 1.0  # 初始速度

        # 设置航点数量
        config.n_waypoints = self.n_waypoints

        return config

    def add_obstacles_on_path(self, config, n_obstacles):
        """
        在路径上添加障碍物

        Args:
            config: 场景配置对象
            n_obstacles: 要添加的障碍物数量
        """
        from ...objects.obstacle3d import Obstacle

        # 在路径的1/3到2/3段添加障碍物
        lengths = np.random.uniform(
            config.path.length * 1/3,
            config.path.length * 2/3,
            n_obstacles
        )

        n_checks = 0
        for l in lengths:
            if n_checks > 1000:
                break
            obstacle_radius = np.random.uniform(low=4, high=10)
            obstacle_coords = config.path(l)
            obstacle = Obstacle(obstacle_radius, obstacle_coords)

            if self.check_object_overlap(obstacle, config.obstacles, config.path):
                n_checks += 1
                continue
            else:
                config.obstacles.append(obstacle)

    def add_random_obstacles(self, config, n_obstacles):
        """
        随机添加障碍物到场景中

        Args:
            config: 场景配置对象
            n_obstacles: 要添加的障碍物数量
        """
        from ...objects.obstacle3d import Obstacle

        n_checks = 0
        while len(config.obstacles) < n_obstacles and n_checks < 1000:
            obstacle_radius = np.random.uniform(low=4, high=10)
            obstacle_coords = np.random.rand(3) * 100 - 50  # 随机位置
            obstacle_coords[2] = -abs(obstacle_coords[2])  # 确保在水下
            obstacle = Obstacle(obstacle_radius, obstacle_coords)

            if self.check_object_overlap(obstacle, config.obstacles, config.path):
                n_checks += 1
                continue
            else:
                config.obstacles.append(obstacle)
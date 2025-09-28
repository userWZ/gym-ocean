"""
Base classes for scenario generation.
"""

import numpy as np
from gym_ocean.objects.current3d import Current
from gym_ocean.objects.QPMI import QPMI, generate_random_waypoints
from gym_ocean.objects.obstacle3d import Obstacle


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


class BaseScenario:
    """
    场景基类，提供公共方法
    """

    def __init__(self, config):
        """
        初始化场景生成器

        Args:
            config: 环境配置字典
        """
        self.n_waypoints = config.get('n_waypoints', 5)
        self.n_int_obstacles = config.get('n_int_obstacles', 3)
        self.n_pro_obstacles = config.get('n_pro_obstacles', 5)
        self.n_adv_obstacles = config.get('n_adv_obstacles', 8)
        self.step_size = config.get('step_size', 0.1)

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
        if np.linalg.norm(path.get_endpoint() - new_obstacle.position) < new_obstacle.radius + 5:
            return True

        # 检查是否与已放置的障碍物重叠
        for obstacle in existing_obstacles:
            if np.linalg.norm(obstacle.position - new_obstacle.position) < new_obstacle.radius + obstacle.radius + 5:
                return True

        return False

    def create_basic_scenario(self):
        """
        创建基础场景配置

        Returns:
            ScenarioConfig: 基础场景配置
        """
        config = ScenarioConfig()

        # 生成随机路径
        waypoints = generate_random_waypoints(self.n_waypoints)
        config.path = QPMI(waypoints)
        config.n_waypoints = self.n_waypoints

        # 无海流
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)

        # 设置初始位置和姿态
        init_pos = [np.random.uniform(0,2)*(-5), np.random.normal(0,1)*5, np.random.normal(0,1)*5]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def add_obstacles_on_path(self, config, n_obstacles, path_start=1/3, path_end=2/3):
        """
        在路径上添加障碍物

        Args:
            config: 场景配置对象
            n_obstacles: 障碍物数量
            path_start: 路径起始比例
            path_end: 路径结束比例
        """
        lengths = np.linspace(config.path.length * path_start, config.path.length * path_end, n_obstacles)
        for l in lengths:
            obstacle_radius = np.random.uniform(low=4, high=10)
            obstacle_coords = config.path(l)
            obstacle = Obstacle(obstacle_radius, obstacle_coords)
            if not self.check_object_overlap(obstacle, config.obstacles, config.path):
                config.obstacles.append(obstacle)

    def add_random_obstacles(self, config, n_obstacles, path_start=1/3, path_end=2/3):
        """
        在路径附近添加随机分布的障碍物

        Args:
            config: 场景配置对象
            n_obstacles: 目标障碍物数量
            path_start: 路径起始比例
            path_end: 路径结束比例
        """
        attempts = 0
        max_attempts = 1000

        while len(config.obstacles) < n_obstacles and attempts < max_attempts:
            s = np.random.uniform(config.path.length * path_start, config.path.length * path_end)
            obstacle_radius = np.random.uniform(low=4, high=10)
            offset = np.random.uniform(low=-(obstacle_radius+10), high=(obstacle_radius+10), size=(1,3))
            obstacle_coords = config.path(s) + offset
            obstacle = Obstacle(obstacle_radius, obstacle_coords[0])

            if not self.check_object_overlap(obstacle, config.obstacles, config.path):
                config.obstacles.append(obstacle)
            attempts += 1

        if attempts >= max_attempts:
            print(f"Warning: Could only place {len(config.obstacles)} out of {n_obstacles} obstacles")
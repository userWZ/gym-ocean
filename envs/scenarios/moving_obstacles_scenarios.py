"""
Scenarios with moving obstacles of various patterns.
"""

import numpy as np
from .base import BaseScenario, ScenarioConfig
from objects.obstacle3d import Obstacle, MovementPattern


class MovingObstaclesScenarios(BaseScenario):
    """
    移动障碍物场景类，包含各种运动模式的障碍物
    """

    def scenario_moving_linear(self):
        """
        线性移动障碍物场景：障碍物沿直线移动

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.create_basic_scenario()

        # 添加几个线性移动的障碍物
        positions = [
            [50, -20, 0],
            [80, 20, -10],
            [120, 0, 5]
        ]
        velocities = [
            [0, 2.0, 0],     # 向y方向移动
            [0, -1.5, 1],    # 向-y和z方向移动
            [-1, 0, 0]       # 向-x方向移动
        ]

        for i, (pos, vel) in enumerate(zip(positions, velocities)):
            obstacle = Obstacle(
                radius=np.random.uniform(4, 8),
                position=pos,
                movement_pattern=MovementPattern.LINEAR,
                velocity=vel
            )
            config.obstacles.append(obstacle)

        return config

    def scenario_moving_circular(self):
        """
        圆形运动障碍物场景：障碍物做圆形运动

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.create_basic_scenario()

        # 添加圆形运动的障碍物
        centers = [
            [60, 0, 0],
            [100, 15, -5]
        ]

        for i, center in enumerate(centers):
            movement_params = {
                'radius': 15.0,
                'center': center,
                'axis': [0, 0, 1] if i == 0 else [1, 0, 0]  # 第一个绕z轴，第二个绕x轴
            }
            obstacle = Obstacle(
                radius=np.random.uniform(4, 8),
                position=center,  # 初始位置
                movement_pattern=MovementPattern.CIRCULAR,
                velocity=1.0,  # 角速度相关
                movement_params=movement_params
            )
            config.obstacles.append(obstacle)

        return config

    def scenario_moving_random(self):
        """
        随机移动障碍物场景：障碍物随机游走

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.create_basic_scenario()

        # 添加随机移动的障碍物
        positions = [
            [40, -10, 5],
            [70, 10, -5],
            [110, 0, 0]
        ]

        for pos in positions:
            movement_params = {
                'change_interval': np.random.uniform(3.0, 8.0)  # 每3-8秒改变方向
            }
            obstacle = Obstacle(
                radius=np.random.uniform(4, 8),
                position=pos,
                movement_pattern=MovementPattern.RANDOM_WALK,
                velocity=np.random.uniform(0.5, 2.0),  # 随机速度
                movement_params=movement_params
            )
            config.obstacles.append(obstacle)

        return config

    def scenario_moving_mixed(self):
        """
        混合移动模式场景：包含多种移动模式的障碍物

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.create_basic_scenario()

        # 静态障碍物
        config.obstacles.append(Obstacle(
            radius=6,
            position=[30, 0, 0],
            movement_pattern=MovementPattern.STATIC
        ))

        # 线性移动障碍物
        config.obstacles.append(Obstacle(
            radius=5,
            position=[60, -15, 0],
            movement_pattern=MovementPattern.LINEAR,
            velocity=[0, 1.5, 0]
        ))

        # 圆形运动障碍物
        config.obstacles.append(Obstacle(
            radius=4,
            position=[90, 0, 0],
            movement_pattern=MovementPattern.CIRCULAR,
            velocity=0.8,
            movement_params={'radius': 12.0, 'center': [90, 0, 0]}
        ))

        # 振荡障碍物
        config.obstacles.append(Obstacle(
            radius=5,
            position=[120, 10, 0],
            movement_pattern=MovementPattern.OSCILLATING,
            velocity=[0, 8, 0],  # 振幅
            movement_params={'frequency': 0.3}
        ))

        # 随机游走障碍物
        config.obstacles.append(Obstacle(
            radius=6,
            position=[75, 20, -10],
            movement_pattern=MovementPattern.RANDOM_WALK,
            velocity=1.2,
            movement_params={'change_interval': 4.0}
        ))

        return config
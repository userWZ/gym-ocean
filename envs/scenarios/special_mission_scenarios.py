"""
Special mission scenarios for various AUV tasks.
"""

import numpy as np
from .base import BaseScenario, ScenarioConfig
from objects.current3d import Current
from objects.QPMI import QPMI
from objects.obstacle3d import Obstacle, MovementPattern


class SpecialMissionScenarios(BaseScenario):
    """
    特殊任务场景类，包含各种实际应用场景
    """

    def scenario_energy_efficient(self):
        """
        能量效率任务：要求以最少能量消耗完成路径跟踪
        特点：较长路径、较低推力限制、能量约束

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 生成较长的曲折路径，增加能量挑战
        waypoints = [
            [0, 0, 0],
            [40, 20, -5],
            [80, -10, -10],
            [120, 30, 5],
            [160, 0, -15],
            [200, -20, 0],
            [240, 10, 10],
            [280, 0, 0]
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 轻微海流增加挑战
        config.current = Current(mu=0.1, Vmin=0.3, Vmax=0.6, Vc_init=0.4,
                                alpha_init=np.random.uniform(-np.pi/2, np.pi/2),
                                beta_init=0, t_step=self.step_size)

        # 添加少量障碍物，主要考验能量管理
        positions = [[80, 0, -5], [160, 15, -10], [240, -15, 5]]
        for pos in positions:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(6, 10),
                position=pos,
                movement_pattern=MovementPattern.STATIC
            ))

        # 设置初始状态
        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        # 高控制惩罚，鼓励节能操作
        config.penalize_control = 2.0

        return config

    def scenario_time_critical(self):
        """
        时间紧迫任务：要求在限定时间内完成任务
        特点：时间限制严格、较高巡航速度要求、动态障碍物

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 中等长度的直接路径
        waypoints = [
            [0, 0, 0],
            [60, 20, -10],
            [120, -15, 5],
            [180, 10, -5],
            [240, 0, 0]
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 添加随机移动障碍物增加难度
        moving_positions = [[40, 10, 0], [100, -10, -5], [160, 15, 5], [200, -5, 0]]
        for pos in moving_positions:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(4, 7),
                position=pos,
                movement_pattern=MovementPattern.RANDOM_WALK,
                velocity=np.random.uniform(0.8, 2.0),
                movement_params={'change_interval': np.random.uniform(2.0, 5.0)}
            ))

        # 添加一些静态障碍物
        static_positions = [[80, 0, 0], [140, -20, -10]]
        for pos in static_positions:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(5, 8),
                position=pos
            ))

        # 中等强度海流
        config.current = Current(mu=0.15, Vmin=0.4, Vmax=0.8, Vc_init=0.6,
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/6, np.pi/6),
                                t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_precision_tracking(self):
        """
        精确跟踪任务：要求高精度路径跟踪
        特点：复杂路径、严格跟踪精度要求、扰动海流

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 生成曲折的精确路径
        t = np.linspace(0, 4*np.pi, 10)
        waypoints = []
        for i, ti in enumerate(t):
            x = i * 20
            y = 15 * np.sin(ti)
            z = 8 * np.cos(ti/2) - 5
            waypoints.append([x, y, z])

        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 添加变化的扰动海流
        config.current = Current(mu=0.3, Vmin=0.2, Vmax=0.5, Vc_init=0.3,
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/8, np.pi/8),
                                t_step=self.step_size)

        # 少量但位置刁钻的障碍物
        critical_points = [len(waypoints)//3, len(waypoints)*2//3]
        for i in critical_points:
            pos = waypoints[i] + np.random.uniform(-8, 8, 3)
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(4, 6),
                position=pos
            ))

        init_pos = waypoints[0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_search_and_rescue(self):
        """
        搜救任务：在指定区域搜索目标并到达救援点
        特点：区域搜索模式、多个检查点、时间压力

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 搜索区域的网格模式路径
        search_area = [50, 150, -20, 20, -10, 10]  # [x_min, x_max, y_min, y_max, z_min, z_max]

        # 生成搜索模式路径（之字形）
        waypoints = [[0, 0, 0]]
        y_positions = np.linspace(search_area[2], search_area[3], 5)

        for i, y in enumerate(y_positions):
            if i % 2 == 0:
                waypoints.extend([[search_area[0], y, search_area[4]],
                                [search_area[1], y, search_area[4]]])
            else:
                waypoints.extend([[search_area[1], y, search_area[5]],
                                [search_area[0], y, search_area[5]]])

        # 最终救援点
        waypoints.append([200, 0, 0])

        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 搜索区域中的"残骸"障碍物
        debris_positions = [
            [80, -10, -5], [120, 15, 0], [100, -5, 8],
            [60, 10, -8], [140, -15, 5], [90, 0, 0]
        ]
        for pos in debris_positions:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(3, 6),
                position=pos
            ))

        # 一些漂浮的移动残骸
        config.obstacles.append(Obstacle(
            radius=5,
            position=[110, 5, -3],
            movement_pattern=MovementPattern.RANDOM_WALK,
            velocity=0.5,
            movement_params={'change_interval': 8.0}
        ))

        # 模拟海况的中等海流
        config.current = Current(mu=0.2, Vmin=0.4, Vmax=0.7, Vc_init=0.5,
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/4, np.pi/4),
                                t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_inspection_task(self):
        """
        检查任务：近距离检查特定目标
        特点：精确定位、近距离操作、多个检查点

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 检查路线包括多个精确检查点
        inspection_targets = [
            [30, 0, 0],    # 检查点1
            [60, 20, -10], # 检查点2
            [90, -15, 5],  # 检查点3
            [120, 10, -5], # 检查点4
            [150, 0, 0]    # 最终点
        ]

        # 为每个检查点创建绕行路径
        waypoints = [[0, 0, 0]]
        for target in inspection_targets:
            # 接近路径
            approach = target + np.array([-10, 0, 0])
            waypoints.extend([approach, target])

        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 在检查目标附近放置需要避开的结构
        for i, target in enumerate(inspection_targets[:-1]):  # 除了最后一点
            # 目标周围的结构障碍物
            structure_points = [
                target + [5, 8, 0],
                target + [5, -8, 0],
                target + [5, 0, 8],
                target + [5, 0, -8]
            ]

            for struct_pos in structure_points:
                config.obstacles.append(Obstacle(
                    radius=3,
                    position=struct_pos
                ))

        # 一些移动的干扰物
        config.obstacles.append(Obstacle(
            radius=4,
            position=[75, 30, 0],
            movement_pattern=MovementPattern.CIRCULAR,
            velocity=0.5,
            movement_params={'radius': 12, 'center': [75, 30, 0]}
        ))

        # 检查环境中的轻微扰动
        config.current = Current(mu=0.2, Vmin=0.1, Vmax=0.3, Vc_init=0.2,
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/8, np.pi/8),
                                t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_emergency_surface(self):
        """
        紧急上浮任务：从深海快速安全上浮
        特点：垂直运动、时间紧迫、障碍物避让

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 从深海到水面的上浮路径
        start_depth = -50
        waypoints = [
            [0, 0, start_depth],      # 深海起点
            [20, 10, start_depth/2],  # 中间深度1
            [40, -5, start_depth/4],  # 中间深度2
            [60, 5, -5],              # 接近水面
            [80, 0, 0]                # 水面目标
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 上浮路径上的障碍物（模拟海底地形、残骸等）
        obstacles_config = [
            # 海底障碍物
            {"pos": [10, -5, start_depth + 5], "radius": 8, "type": "static"},
            {"pos": [25, 15, start_depth/2 + 5], "radius": 6, "type": "static"},
            # 中层漂浮物
            {"pos": [35, -10, start_depth/4], "radius": 4, "type": "drift"},
            {"pos": [55, 8, -15], "radius": 5, "type": "drift"},
            # 表层障碍物
            {"pos": [70, -8, -3], "radius": 6, "type": "surface"}
        ]

        for obs_config in obstacles_config:
            if obs_config["type"] == "drift":
                # 漂流障碍物
                config.obstacles.append(Obstacle(
                    radius=obs_config["radius"],
                    position=obs_config["pos"],
                    movement_pattern=MovementPattern.LINEAR,
                    velocity=[0.2, np.random.uniform(-0.5, 0.5), 0.1]
                ))
            else:
                # 静态障碍物
                config.obstacles.append(Obstacle(
                    radius=obs_config["radius"],
                    position=obs_config["pos"]
                ))

        # 上升过程中的海流变化（深度相关）
        config.current = Current(mu=0.25, Vmin=0.5, Vmax=1.0, Vc_init=0.7,
                                alpha_init=np.pi/4,
                                beta_init=np.pi/6,  # 向上的海流分量
                                t_step=self.step_size)

        init_pos = [0, 0, start_depth]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config
import numpy as np
from gym_ocean.objects.current3d import Current
from gym_ocean.objects.QPMI import QPMI, generate_random_waypoints
from gym_ocean.objects.obstacle3d import Obstacle, MovementPattern

# 测试路径点定义
test_waypoints = np.array([np.array([0,0,0]), np.array([20,10,15]), np.array([50,20,20]), np.array([80,20,40]), np.array([90,50,50]),
                           np.array([80,80,60]), np.array([50,80,20]), np.array([20,60,15]), np.array([20,40,10]), np.array([0,0,0])])

test_waypoints = np.array([np.array([0,0,0]), np.array([50,15,5]), np.array([80,5,-5]), np.array([120,10,0]), np.array([150,0,0])])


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


class ScenarioGenerator:
    """
    场景生成器类
    
    负责生成各种训练和测试场景，包括路径、障碍物、海流等配置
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
        
        # 场景选择字典
        self.scenario_switch = {
            # 训练场景
            "beginner": self.scenario_beginner,          # 初学者：只有路径跟踪
            "intermediate": self.scenario_intermediate,   # 中级：路径上有障碍物
            "proficient": self.scenario_proficient,      # 熟练：更多障碍物
            "advanced": self.scenario_advanced,          # 高级：随机分布障碍物
            "expert": self.scenario_expert,              # 专家：添加海流
            # 移动障碍物场景
            "moving_linear": self.scenario_moving_linear,        # 线性移动障碍物
            "moving_circular": self.scenario_moving_circular,    # 圆形运动障碍物
            "moving_random": self.scenario_moving_random,        # 随机移动障碍物
            "moving_mixed": self.scenario_moving_mixed,          # 混合移动模式
            # 特殊任务场景
            "energy_efficient": self.scenario_energy_efficient,     # 能量效率任务
            "time_critical": self.scenario_time_critical,           # 时间紧迫任务
            "precision_tracking": self.scenario_precision_tracking, # 精确跟踪任务
            "multi_target": self.scenario_multi_target,             # 多目标访问任务
            "dynamic_current": self.scenario_dynamic_current,       # 动态海流任务
            "constrained_space": self.scenario_constrained_space,   # 受限空间任务
            "formation_following": self.scenario_formation_following,# 编队跟随任务
            "search_and_rescue": self.scenario_search_and_rescue,   # 搜救任务
            "patrol_mission": self.scenario_patrol_mission,         # 巡逻任务
            "cargo_transport": self.scenario_cargo_transport,       # 货物运输任务
            "inspection_task": self.scenario_inspection_task,       # 检查任务
            "emergency_surface": self.scenario_emergency_surface,   # 紧急上浮任务
            # 测试场景
            "test_path": self.scenario_test_path,
            "test_path_current": self.scenario_test_path_current,
            "test": self.scenario_test,
            "test_current": self.scenario_test_current,
            "horizontal": self.scenario_horizontal_test,
            "vertical": self.scenario_vertical_test,
            "deadend": self.scenario_deadend_test
        }
    
    def generate_scenario(self, scenario_name):
        """
        生成指定场景
        
        Args:
            scenario_name: 场景名称
            
        Returns:
            ScenarioConfig: 场景配置对象
        """
        scenario_func = self.scenario_switch.get(scenario_name, lambda: print(f"Invalid scenario: {scenario_name}"))
        return scenario_func()
    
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
    
    def scenario_beginner(self):
        """
        初学者场景：只有基本的路径跟踪，没有障碍物和海流
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()
        
        # 无海流
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)
        
        # 生成随机路径
        waypoints = generate_random_waypoints(self.n_waypoints)
        config.path = QPMI(waypoints)
        config.n_waypoints = self.n_waypoints
        
        # 设置初始位置和姿态
        init_pos = [np.random.uniform(0,2)*(-5), np.random.normal(0,1)*5, np.random.normal(0,1)*5]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])
        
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
        lengths = np.linspace(config.path.length*1/3, config.path.length*2/3, self.n_int_obstacles)
        for l in lengths:
            obstacle_radius = np.random.uniform(low=4,high=10)
            obstacle_coords = config.path(l)
            obstacle = Obstacle(obstacle_radius, obstacle_coords)
            if self.check_object_overlap(obstacle, config.obstacles, config.path):
                continue
            else:
                config.obstacles.append(obstacle)
        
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
                obstacle_radius = np.random.uniform(low=4,high=10)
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
        while len(config.obstacles) < self.n_adv_obstacles:
            s = np.random.uniform(config.path.length*1/3, config.path.length*2/3)
            obstacle_radius = np.random.uniform(low=4,high=10)
            obstacle_coords = config.path(s) + np.random.uniform(low=-(obstacle_radius+10), high=(obstacle_radius+10), size=(1,3))
            obstacle = Obstacle(obstacle_radius, obstacle_coords[0])
            if self.check_object_overlap(obstacle, config.obstacles, config.path):
                continue
            else:
                config.obstacles.append(obstacle)
        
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
    
    def scenario_test_path(self):
        """
        测试场景：使用预定义的测试路径
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()
        
        config.n_waypoints = len(test_waypoints)
        config.path = QPMI(test_waypoints)
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)
        
        init_pos = [0,0,0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])
        
        return config
    
    def scenario_test_path_current(self):
        """
        测试场景：预定义路径 + 海流
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_test_path()
        config.current = Current(mu=0, Vmin=0.75, Vmax=0.75, Vc_init=0.75, alpha_init=np.pi/4, beta_init=np.pi/6, t_step=0)
        
        return config
    
    def scenario_test(self):
        """
        测试场景：预定义路径 + 单个障碍物
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_test_path()
        config.obstacles.append(Obstacle(radius=10, position=config.path(config.path.length/2)))
        
        return config
    
    def scenario_test_current(self):
        """
        测试场景：预定义路径 + 障碍物 + 海流
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_test()
        # 恒定海流（用于报告的可重复性）
        config.current = Current(mu=0, Vmin=0.75, Vmax=0.75, Vc_init=0.75, alpha_init=np.pi/4, beta_init=np.pi/6, t_step=0)
        
        return config
    
    def scenario_horizontal_test(self):
        """
        水平测试场景：测试水平面避障能力
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()
        
        waypoints = [(0,0,0), (50,0,0), (100,0,0)]
        config.path = QPMI(waypoints)
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)
        
        # 在路径中间放置一排水平障碍物
        for i in range(7):
            y = -30+10*i
            config.obstacles.append(Obstacle(radius=5, position=[50,y,0]))
        
        init_pos = [0,0,0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])
        
        return config
    
    def scenario_vertical_test(self):
        """
        垂直测试场景：测试垂直面避障能力
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()
        
        waypoints = [(0,0,0), (50,0,0), (100,0,0)]
        config.path = QPMI(waypoints)
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)
        
        # 在路径中间放置一排垂直障碍物
        for i in range(7):
            z = -30+10*i
            config.obstacles.append(Obstacle(radius=5, position=[50,0,z]))
        
        init_pos = [0,0,0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])
        
        return config
    
    def scenario_deadend_test(self):
        """
        死胡同测试场景：测试复杂3D环境中的避障能力
        
        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()
        
        waypoints = [(0,0,0), (50,0,0), (100,0,0)]
        config.path = QPMI(waypoints)
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)
        
        radius = 25
        angles = np.linspace(-90, 90, 10)*np.pi/180
        obstacle_radius = (angles[1]-angles[0])*radius/2
        
        # 创建半球形障碍物分布
        for ang1 in angles:
            for ang2 in angles:
                x = 30+radius*np.cos(ang1)*np.cos(ang2)
                y = radius*np.cos(ang1)*np.sin(ang2)
                z = -radius*np.sin(ang1)
                config.obstacles.append(Obstacle(obstacle_radius, [x, y, z]))
        
        init_pos = [0,0,0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_moving_linear(self):
        """
        线性移动障碍物场景：障碍物沿直线移动

        Returns:
            ScenarioConfig: 场景配置
        """
        config = self.scenario_beginner()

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
        config = self.scenario_beginner()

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
        config = self.scenario_beginner()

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
        config = self.scenario_beginner()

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

    # ============== 特殊任务场景 ==============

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

    def scenario_multi_target(self):
        """
        多目标访问任务：要求按顺序访问多个目标点
        特点：多个关键点、分支路径、目标检测

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 创建星形路径访问多个目标
        center = [100, 0, 0]
        targets = []
        main_waypoints = [[0, 0, 0]]

        # 生成5个目标点
        for i in range(5):
            angle = i * 2 * np.pi / 5
            target = [center[0] + 40*np.cos(angle),
                     center[1] + 40*np.sin(angle),
                     center[2] + 10*np.sin(i)]
            targets.append(target)
            main_waypoints.extend([center, target])

        main_waypoints.append(center)  # 回到中心

        config.path = QPMI(main_waypoints)
        config.n_waypoints = len(main_waypoints)

        # 在每个目标周围放置障碍物群
        for target in targets:
            for j in range(3):
                angle = j * 2 * np.pi / 3
                pos = [target[0] + 15*np.cos(angle),
                      target[1] + 15*np.sin(angle),
                      target[2] + np.random.uniform(-5, 5)]
                config.obstacles.append(Obstacle(
                    radius=np.random.uniform(3, 6),
                    position=pos
                ))

        # 轻微海流
        config.current = Current(mu=0.1, Vmin=0.2, Vmax=0.4, Vc_init=0.3,
                                alpha_init=np.pi/4, beta_init=0, t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_dynamic_current(self):
        """
        动态海流任务：海流强度和方向动态变化
        特点：时变海流、海流预测挑战

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 标准路径
        waypoints = generate_random_waypoints(6)
        config.path = QPMI(waypoints)
        config.n_waypoints = 6

        # 强动态海流
        config.current = Current(mu=0.5, Vmin=0.8, Vmax=1.5, Vc_init=1.0,
                                alpha_init=np.random.uniform(-np.pi, np.pi),
                                beta_init=np.random.uniform(-np.pi/3, np.pi/3),
                                t_step=self.step_size)

        # 中等难度障碍物
        lengths = np.linspace(config.path.length*0.2, config.path.length*0.8, 4)
        for l in lengths:
            pos = config.path(l) + np.random.uniform(-10, 10, 3)
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(5, 8),
                position=pos
            ))

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        config.penalize_control = 1.5

        return config

    def scenario_constrained_space(self):
        """
        受限空间任务：在狭窄空间中导航
        特点：边界约束、狭窄通道、密集障碍物

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 创建穿越狭窄通道的路径
        waypoints = [
            [0, 0, 0],
            [30, 0, 0],
            [60, 0, 0],    # 进入通道
            [90, 0, 0],    # 通道中间
            [120, 0, 0],   # 出通道
            [150, 20, -10],
            [180, 0, 0]
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 创建通道边界（墙壁效果）
        channel_start, channel_end = 50, 110
        channel_width = 20

        # 上下边界障碍物
        for x in range(channel_start, channel_end, 8):
            # 上边界
            config.obstacles.append(Obstacle(3, [x, channel_width/2, 0]))
            config.obstacles.append(Obstacle(3, [x, channel_width/2, 8]))
            config.obstacles.append(Obstacle(3, [x, channel_width/2, -8]))
            # 下边界
            config.obstacles.append(Obstacle(3, [x, -channel_width/2, 0]))
            config.obstacles.append(Obstacle(3, [x, -channel_width/2, 8]))
            config.obstacles.append(Obstacle(3, [x, -channel_width/2, -8]))

        # 通道内的移动障碍物
        config.obstacles.append(Obstacle(
            radius=4,
            position=[75, 5, 0],
            movement_pattern=MovementPattern.OSCILLATING,
            velocity=[0, 8, 0],
            movement_params={'frequency': 0.2}
        ))

        config.obstacles.append(Obstacle(
            radius=3,
            position=[95, -5, 3],
            movement_pattern=MovementPattern.LINEAR,
            velocity=[0, 1.5, 0]
        ))

        # 无海流，专注于空间约束
        config.current = Current(mu=0, Vmin=0, Vmax=0, Vc_init=0, alpha_init=0, beta_init=0, t_step=0)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_formation_following(self):
        """
        编队跟随任务：跟随虚拟领导者或预定编队
        特点：编队保持、相对位置控制

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 领导者路径（复杂机动）
        waypoints = [
            [0, 0, 0],
            [40, 20, -5],
            [80, 20, -10],
            [120, -20, -5],
            [160, -20, 5],
            [200, 0, 0]
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 编队中其他虚拟成员作为移动"障碍物"（需要避开但不能离太远）
        formation_offset = [[-15, -10, 0], [-15, 10, 0], [-30, 0, 5]]

        for i, offset in enumerate(formation_offset):
            # 创建跟随路径的移动障碍物
            config.obstacles.append(Obstacle(
                radius=4,
                position=np.array(waypoints[0]) + offset,
                movement_pattern=MovementPattern.LINEAR,
                velocity=[1.0, 0, 0]  # 简化的编队成员运动
            ))

        # 外部威胁障碍物
        threat_positions = [[60, 40, 0], [100, -40, -10], [140, 30, 5]]
        for pos in threat_positions:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(6, 9),
                position=pos,
                movement_pattern=MovementPattern.RANDOM_WALK,
                velocity=0.8,
                movement_params={'change_interval': 6.0}
            ))

        # 轻微海流
        config.current = Current(mu=0.1, Vmin=0.2, Vmax=0.4, Vc_init=0.3,
                                alpha_init=np.pi/6, beta_init=0, t_step=self.step_size)

        init_pos = [0, 0, 0]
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

    def scenario_patrol_mission(self):
        """
        巡逻任务：周期性巡逻指定路线
        特点：循环路径、警戒区域、可疑目标

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 巡逻路线（矩形巡逻）
        patrol_points = [
            [0, 0, 0],
            [100, 0, 0],      # 东边界
            [100, 50, -5],    # 东北角
            [0, 50, -5],      # 北边界
            [0, 0, 0]         # 回到起点
        ]
        config.path = QPMI(patrol_points)
        config.n_waypoints = len(patrol_points)

        # 巡逻区域内的"可疑目标"（移动障碍物）
        suspicious_targets = [
            [30, 20, 0], [70, 30, -3], [50, 10, 2]
        ]

        for target in suspicious_targets:
            config.obstacles.append(Obstacle(
                radius=4,
                position=target,
                movement_pattern=MovementPattern.RANDOM_WALK,
                velocity=np.random.uniform(0.3, 1.0),
                movement_params={'change_interval': np.random.uniform(5.0, 10.0)}
            ))

        # 巡逻区域边界的一些固定威胁
        border_threats = [
            [50, -10, 0],   # 南边界外
            [110, 25, 0],   # 东边界外
            [25, 60, 0]     # 北边界外
        ]

        for threat in border_threats:
            config.obstacles.append(Obstacle(
                radius=np.random.uniform(5, 8),
                position=threat
            ))

        # 巡逻环境的海流
        config.current = Current(mu=0.15, Vmin=0.3, Vmax=0.6, Vc_init=0.4,
                                alpha_init=np.pi/3, beta_init=0, t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        return config

    def scenario_cargo_transport(self):
        """
        货物运输任务：携带虚拟货物的运输任务
        特点：载重影响、平稳运行要求、货物保护

        Returns:
            ScenarioConfig: 场景配置
        """
        config = ScenarioConfig()

        # 运输路线（相对平直但有必要的绕行）
        waypoints = [
            [0, 0, 0],
            [60, 10, -2],
            [120, -5, -5],
            [180, 15, -3],
            [240, 0, 0]
        ]
        config.path = QPMI(waypoints)
        config.n_waypoints = len(waypoints)

        # 运输路线上的障碍区域
        hazard_zones = [
            [40, 0, 0], [100, -10, -5], [160, 20, 0], [200, -15, 5]
        ]

        for zone_center in hazard_zones:
            # 每个危险区域有多个小障碍物
            for i in range(3):
                offset = np.random.uniform(-8, 8, 3)
                config.obstacles.append(Obstacle(
                    radius=np.random.uniform(3, 5),
                    position=zone_center + offset
                ))

        # 一些移动的"交通"
        traffic_positions = [[80, 20, 0], [140, -20, 5], [220, 10, -5]]
        for pos in traffic_positions:
            config.obstacles.append(Obstacle(
                radius=6,
                position=pos,
                movement_pattern=MovementPattern.LINEAR,
                velocity=np.random.choice([[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]])
            ))

        # 温和海流，模拟运输环境
        config.current = Current(mu=0.1, Vmin=0.2, Vmax=0.4, Vc_init=0.3,
                                alpha_init=0, beta_init=0, t_step=self.step_size)

        init_pos = [0, 0, 0]
        init_attitude = np.array([0, config.path.get_direction_angles(0)[1], config.path.get_direction_angles(0)[0]])
        config.initial_state = np.hstack([init_pos, init_attitude])

        # 较高的控制惩罚，鼓励平稳操作
        config.penalize_control = 1.8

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
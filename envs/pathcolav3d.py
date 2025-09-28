import numpy as np
import gymnasium as gym
import gym_ocean.utils.geomutils as geom
import matplotlib.pyplot as plt
import skimage.measure

from gym_ocean.objects.auv3d import AUV3D
from gym_ocean.objects.current3d import Current
from gym_ocean.objects.QPMI import QPMI, generate_random_waypoints
from gym_ocean.objects.path3d import Path3D
from gym_ocean.objects.obstacle3d import Obstacle
from gym_ocean.utils.controllers import PI, PID
from gym_ocean.envs.scenarios import ScenarioGenerator
from gym_ocean.utils.visualization import EnvironmentVisualizer


class PathColav3d(gym.Env):
    """
    3D路径跟踪与避障环境类

    创建一个包含AUV、路径和障碍物的强化学习环境。
    该环境用于训练AUV进行3D路径跟踪和障碍物避障。

    主要功能：
    - 提供多种训练场景（从初学者到专家级别）
    - 3D传感器模拟（声纳）
    - 路径跟踪误差计算
    - 碰撞检测
    - 奖励函数设计
    - 可选的能量约束功能

    配置参数：
    - enable_energy_constraint: bool, 是否启用能量约束和相关奖励/惩罚 (默认: True)
      当设为False时，将禁用能量相关的约束评估、奖励计算和观测数据
    """
    
    def __init__(self, env_config, scenario="beginner"):
        """
        初始化环境

        Args:
            env_config: 环境配置字典
            scenario: 场景类型，默认为"beginner"
        """
        # 将配置参数设置为类属性
        for key in env_config:
            setattr(self, key, env_config[key])

        # 能量约束控制参数
        self.enable_energy_constraint = getattr(self, 'enable_energy_constraint', True)  # 默认启用能量约束

        # 计算观测空间维度：状态 + 误差 + 输入 + 传感器数据 + 能量数据（可选）
        energy_obs_size = 3 if self.enable_energy_constraint else 0  # 能量观测维度
        self.n_observations = self.n_obs_states + self.n_obs_errors + self.n_obs_inputs + self.sensor_input_size[0]*self.sensor_input_size[1] + energy_obs_size
        
        # 定义动作空间：推力、舵角和升降舵角度
        self.action_space = gym.spaces.Box(low=np.array([0, -1, -1], dtype=np.float32),
                                           high=np.array([1, 1, 1], dtype=np.float32),
                                           dtype=np.float32)
        
        # 定义观测空间：所有观测值都归一化到[-1, 1]
        self.observation_space = gym.spaces.Box(low=np.array([-1]*self.n_observations, dtype=np.float32),
                                                high=np.array([1]*self.n_observations, dtype=np.float32),
                                                dtype=np.float32)
        
        self.scenario = scenario
        
        # 传感器配置
        self.n_sensor_readings = self.sensor_suite[0]*self.sensor_suite[1]
        max_horizontal_angle = self.sensor_span[0]/2  # 水平扫描角度
        max_vertical_angle = self.sensor_span[1]/2    # 垂直扫描角度
        
        # 生成传感器扫描方向
        self.sectors_horizontal = np.linspace(-max_horizontal_angle*np.pi/180, max_horizontal_angle*np.pi/180, self.sensor_suite[0])
        self.sectors_vertical =  np.linspace(-max_vertical_angle*np.pi/180, max_vertical_angle*np.pi/180, self.sensor_suite[1])
        
        # 传感器更新步长
        self.update_sensor_step= 1/(self.step_size*self.sensor_frequency)
        
        # 创建场景生成器
        self.scenario_generator = ScenarioGenerator(env_config)

        self.reset()

    def seed(self, seed=None):
        """
        设置随机种子
        
        Args:
            seed: 随机种子值
        """
        if seed is not None:
            np.random.seed(seed)
        return [seed]

    def reset(self, seed=None, options=None):
        """
        重置环境到初始状态
        
        Args:
            seed: 随机种子
            options: 额外选项
            
        Returns:
            observation: 初始观测值
            info: 信息字典
        """
        # 设置随机种子
        if seed is not None:
            np.random.seed(seed)
        
        # 初始化环境变量
        self.vessel = None          # AUV对象
        self.path = None            # 路径对象
        self.u_error = None         # 速度误差
        self.e = None              # 横向误差
        self.h = None              # 高度误差
        self.chi_error = None       # 航向误差
        self.upsilon_error = None   # 俯仰角误差
        self.waypoint_index = 0     # 当前目标航点索引
        self.prog = 0              # 路径进度
        self.path_prog = []        # 路径进度历史
        self.success = False       # 是否成功完成任务

        # 障碍物相关
        self.obstacles = []         # 所有障碍物
        self.nearby_obstacles = []  # 附近的障碍物
        self.sensor_readings = np.zeros(shape=self.sensor_suite, dtype=float)  # 传感器读数
        self.collided = False      # 是否碰撞
        self.penalize_control = 0.0  # 控制惩罚权重

        # 观测和历史记录
        self.observation = None
        self.action_derivative = np.zeros(self.n_actuators)  # 动作导数
        self.past_states = []      # 历史状态
        self.past_actions = []     # 历史动作
        self.past_errors = []      # 历史误差
        self.past_obs = []         # 历史观测
        self.current_history = []  # 海流历史
        self.time = []            # 时间历史
        self.total_t_steps = 0    # 总时间步数
        self.reward = 0           # 累计奖励
        
        # 能量消耗相关
        self.energy_consumption = 0.0  # 当前能量消耗
        self.total_energy_consumed = 0.0  # 总能量消耗
        self.energy_efficiency = 0.0   # 能量效率
        self.energy_history = []       # 能量消耗历史

        # 生成环境
        self.generate_environment()
        # 更新控制误差
        self.update_control_errors()
        # 获取初始观测
        self.observation = self.observe(np.zeros(6, dtype=float))
        return self.observation, {}

    def generate_environment(self):
        """
        根据选定的场景生成环境
        包括AUV、路径、障碍物和海流
        """     
        # 使用场景生成器生成场景配置
        scenario_config = self.scenario_generator.generate_scenario(self.scenario)
        
        # 应用场景配置
        self.path = scenario_config.path
        self.current = scenario_config.current
        self.obstacles = scenario_config.obstacles
        self.penalize_control = scenario_config.penalize_control
        
        # 更新航点数量（如果场景有指定）
        if scenario_config.n_waypoints is not None:
            self.n_waypoints = scenario_config.n_waypoints
        
        # 生成AUV
        self.vessel = AUV3D(self.step_size, scenario_config.initial_state)
        
        # 重置AUV的能量消耗跟踪
        self.vessel.reset_energy_tracking()
        
        # 推力现在由强化学习直接控制，无需单独的控制器
    


    def step(self, action):
        """
        执行一个时间步的环境仿真

        Args:
            action: 动作向量 [推力, 方向舵角, 升降舵角]

        Returns:
            observation: 下一步观测值
            reward: 即时奖励
            terminated: 是否结束
            truncated: 是否截断
            info: 信息字典
        """
        # 更新移动障碍物位置
        self.update_moving_obstacles()

        # 仿真海流
        self.current.sim()
        nu_c = self.current(self.vessel.state)
        self.current_history.append(nu_c[0:3])

        # 仿真AUV动力学一个时间步
        self.update_control_errors()
        # 动作已经包含推力，直接使用RL输出的完整动作向量 [推力, 舵角, 升降舵角]
        action = np.clip(action, np.array([0, -1, -1]), np.array([1, 1, 1]))  # 限制动作范围

        # 计算动作导数（用于平滑性惩罚）
        if len(self.past_actions) > 0:
            self.action_derivative = (action-self.past_actions[-1])/(self.step_size)

        # 执行动作并记录状态
        self.vessel.step(action, nu_c)
        self.past_states.append(np.copy(self.vessel.state))
        self.past_errors.append(np.array([self.u_error, self.chi_error, self.e, self.upsilon_error, self.h]))
        self.past_actions.append(self.vessel.input)
        
        # 更新能量消耗信息
        self.energy_consumption = self.vessel.power_consumption
        self.total_energy_consumed = self.vessel.total_energy_consumed
        self.energy_history.append(self.total_energy_consumed)
        
        # 计算能量效率 (基于路径进度和能量消耗)
        if self.path and self.total_energy_consumed > 0:
            progress_ratio = self.prog / max(1, self.path.length)
            self.energy_efficiency = progress_ratio / (self.total_energy_consumed / 1000)  # 归一化到合理范围
        else:
            self.energy_efficiency = 0.0

        # 更新路径进度
        if self.path:
            self.prog = self.path.get_closest_u(self.vessel.position, self.waypoint_index)
            self.path_prog.append(self.prog)
            
            # 检查是否通过了航点
            k = self.path.get_u_index(self.prog)
            if k > self.waypoint_index:
                print("Passed waypoint {:d}".format(k+1))
                self.waypoint_index = k
        
        # 计算纯任务性能奖励
        done, step_reward, reward_components = self.step_reward(self.observation, action)

        # 计算安全约束
        constraint_info = self.evaluate_safety_constraints(action)

        # 构建信息字典
        info = {
            'reward_components': reward_components,
            'constraints': constraint_info,
            'success': getattr(self, 'success', False)
        }

        # 获取下一步观测
        self.observation = self.observe(nu_c)
        self.past_obs.append(self.observation)

        # 保存仿真时间信息
        self.total_t_steps += 1
        self.time.append(self.total_t_steps*self.step_size)
        
        return self.observation, step_reward, done, False, info

    def observe(self, nu_c):
        """
        获取环境观测值
        
        Args:
            nu_c: 海流速度向量
            
        Returns:
            obs: 归一化的观测向量
        """
        obs = np.zeros((self.n_observations,), dtype=np.float32)
        
        # AUV状态观测（归一化到[-1,1]）
        obs[0] = np.clip(self.vessel.relative_velocity[0] / 2, -1, 1)    # 前向速度
        obs[1] = np.clip(self.vessel.relative_velocity[1] / 0.3, -1, 1)  # 横向速度
        obs[2] = np.clip(self.vessel.relative_velocity[2] / 0.3, -1, 1)  # 垂直速度
        obs[3] = np.clip(self.vessel.roll / np.pi, -1, 1)               # 横滚角
        obs[4] = np.clip(self.vessel.pitch / np.pi, -1, 1)              # 俯仰角
        obs[5] = np.clip(self.vessel.heading / np.pi, -1, 1)            # 航向角
        obs[6] = np.clip(self.vessel.angular_velocity[0] / 1.2, -1, 1)  # 横滚角速度
        obs[7] = np.clip(self.vessel.angular_velocity[1] / 0.4, -1, 1)  # 俯仰角速度
        obs[8] = np.clip(self.vessel.angular_velocity[2] / 0.4, -1, 1)  # 偏航角速度
        
        # 海流观测
        obs[9] = np.clip(nu_c[0] / 1, -1, 1)   # 海流北向分量
        obs[10] = np.clip(nu_c[1] / 1, -1, 1)  # 海流东向分量
        obs[11] = np.clip(nu_c[2] / 1, -1, 1)  # 海流垂向分量
        
        # 路径跟踪误差
        obs[12] = self.chi_error      # 航向误差
        obs[13] = self.upsilon_error  # 俯仰角误差

        # 更新传感器读数（声纳数据）
        if self.total_t_steps % self.update_sensor_step == 0:
            self.update_nearby_obstacles()     # 更新附近障碍物
            self.update_sensor_readings()      # 更新传感器读数
            # 下采样传感器数据到配置的sensor_input_size
            target_size = (self.sensor_input_size[0], self.sensor_input_size[1])
            current_size = self.sensor_readings.shape
            if target_size == current_size:
                # 无需下采样
                self.sonar_observations = self.sensor_readings
            else:
                # 需要下采样
                block_size = (current_size[0] // target_size[0], current_size[1] // target_size[1])
                self.sonar_observations = skimage.measure.block_reduce(self.sensor_readings, block_size, np.max)
        
        # 传感器观测数据
        sensor_end_idx = 14 + self.sensor_input_size[0] * self.sensor_input_size[1]
        obs[14:sensor_end_idx] = self.sonar_observations.flatten()

        # 能量消耗观测（可选）
        if self.enable_energy_constraint:
            energy_start_idx = 14 + self.sensor_input_size[0] * self.sensor_input_size[1]
            obs[energy_start_idx] = np.clip(self.energy_consumption / 100.0, -1, 1)  # 当前功率消耗
            obs[energy_start_idx + 1] = np.clip(self.total_energy_consumed / 10000.0, -1, 1)  # 总能量消耗
            obs[energy_start_idx + 2] = np.clip(self.energy_efficiency, -1, 1)  # 能量效率
        
        return obs.astype(np.float32)

    def step_reward(self, obs, action):
        """
        计算纯任务性能奖励函数（Safe RL框架）

        奖励只关注路径跟踪性能，安全约束在constraint系统中处理

        Args:
            obs: 当前观测值
            action: 执行的动作

        Returns:
            done: 是否结束回合
            step_reward: 即时奖励
            reward_components: 奖励分量字典
        """
        done = False
        reward_components = {}

        # 1. 路径跟踪奖励（主要任务目标）
        reward_components['path_tracking'] = self.compute_path_tracking_reward()

        # 2. 任务完成奖励
        reward_components['completion'] = self.compute_completion_reward()

        # 3. 控制品质奖励（平滑性，非安全约束）
        reward_components['control_quality'] = self.compute_control_quality_reward(action)

        # 4. 运动稳定性奖励（任务相关）
        reward_components['motion_stability'] = self.compute_motion_stability_reward()

        # 计算总奖励（纯任务性能）
        step_reward = sum(reward_components.values())
        self.reward += step_reward

        # 检查碰撞
        for obstacle in self.nearby_obstacles:
            if np.linalg.norm(obstacle.position - self.vessel.position) <= obstacle.radius + self.vessel.safety_radius:
                self.collided = True
        
        # 结束条件检查
        end_cond_1 = self.reward < self.min_reward                    # 奖励过低
        end_cond_2 = self.total_t_steps >= self.max_t_steps          # 超时
        end_cond_3 = np.linalg.norm(self.path.get_endpoint()-self.vessel.position) < self.accept_rad and self.waypoint_index == self.n_waypoints-2  # 到达终点
        end_cond_4 = abs(self.prog - self.path.length) <= self.accept_rad/2.0  # 完成路径

        if end_cond_1 or end_cond_2 or end_cond_3 or end_cond_4:
            if end_cond_3:
                print("AUV reached target!")
                self.success = True
            elif self.collided:
                print("AUV collided!")
                print(np.round(self.sensor_readings,2))
                self.success = False
            print("Episode finished after {} timesteps with reward: {}".format(self.total_t_steps, self.reward.round(1)))
            done = True

        return done, step_reward, reward_components

    def update_control_errors(self):
        """
        更新路径跟踪控制误差
        包括速度误差、航向误差、横向误差和俯仰角误差
        """
        # 更新巡航速度误差
        self.u_error = np.clip((self.cruise_speed - self.vessel.relative_velocity[0])/2, -1, 1)
        self.chi_error = 0.0
        self.e = 0.0
        self.upsilon_error = 0.0
        self.h = 0.0

        # 获取路径的航向角和俯仰角
        s = self.prog
        chi_p, upsilon_p = self.path.get_direction_angles(s)

        # 计算跟踪误差
        SF_rotation = geom.Rzyx(0,upsilon_p,chi_p)  # 路径坐标系旋转矩阵
        epsilon = np.transpose(SF_rotation).dot(self.vessel.position-self.path(self.prog))
        e = epsilon[1]  # 横向误差
        h = epsilon[2]  # 高度误差

        # 从跟踪误差计算期望的航向角和俯仰角
        chi_r = np.arctan2(-e, self.la_dist)  # 期望航向修正
        upsilon_r = np.arctan2(h, np.sqrt(e**2 + self.la_dist**2))  # 期望俯仰角修正
        chi_d = chi_p + chi_r      # 期望航向角
        upsilon_d = upsilon_p + upsilon_r  # 期望俯仰角
        
        # 计算误差并归一化
        self.chi_error = np.clip(geom.ssa(self.vessel.chi - chi_d)/np.pi, -1, 1)
        self.e = e
        self.upsilon_error = np.clip(geom.ssa(self.vessel.upsilon - upsilon_d)/np.pi, -1, 1)
        self.h = h

    def update_nearby_obstacles(self):
        """
        更新附近障碍物数组
        只考虑在传感器范围内或可能发生碰撞的障碍物
        """
        self.nearby_obstacles = []
        for obstacle in self.obstacles:
            distance_vec_NED = obstacle.position - self.vessel.position
            distance = np.linalg.norm(distance_vec_NED)
            
            # 转换到AUV本体坐标系
            distance_vec_BODY = np.transpose(geom.Rzyx(*self.vessel.attitude)).dot(distance_vec_NED)
            heading_angle_BODY = np.arctan2(distance_vec_BODY[1], distance_vec_BODY[0])
            pitch_angle_BODY = np.arctan2(distance_vec_BODY[2], np.sqrt(distance_vec_BODY[0]**2 + distance_vec_BODY[1]**2))
            
            # 检查障碍物是否在声纳扫描范围内
            if distance - self.vessel.safety_radius - obstacle.radius <= self.sonar_range and abs(heading_angle_BODY) <= self.sensor_span[0]*np.pi/180 \
            and abs(pitch_angle_BODY) <= self.sensor_span[1]*np.pi/180:
                self.nearby_obstacles.append(obstacle)
            elif distance <= obstacle.radius + self.vessel.safety_radius:
                self.nearby_obstacles.append(obstacle)

    def update_sensor_readings(self):
        """
        更新声纳传感器读数
        计算每个传感器扫描方向上的障碍物接近度
        """
        self.sensor_readings = np.zeros(shape=self.sensor_suite, dtype=float)
        for obstacle in self.nearby_obstacles:
            for i in range(self.sensor_suite[0]):
                alpha = self.vessel.heading + self.sectors_horizontal[i]  # 水平扫描角
                for j in range(self.sensor_suite[1]):
                    beta = self.vessel.pitch + self.sectors_vertical[j]   # 垂直扫描角
                    _, closeness = self.calculate_object_distance(alpha, beta, obstacle)
                    # 取多个障碍物中最近的距离
                    self.sensor_readings[j,i] = max(closeness, self.sensor_readings[j,i])

    def update_moving_obstacles(self):
        """
        更新所有移动障碍物的位置
        """
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
                obstacle.update(self.step_size)

    def calculate_object_distance(self, alpha, beta, obstacle):
        """
        沿声纳射线搜索障碍物
        
        Args:
            alpha: 水平角度
            beta: 垂直角度
            obstacle: 障碍物对象
            
        Returns:
            s: 到障碍物的距离
            closeness: 接近度（0-1，1表示最近）
        """
        s = 0
        while s < self.sonar_range:
            # 计算射线上的点
            x = self.vessel.position[0] + s*np.cos(alpha)*np.cos(beta)
            y = self.vessel.position[1] + s*np.sin(alpha)*np.cos(beta)
            z = self.vessel.position[2] - s*np.sin(beta)
            
            # 检查是否碰到障碍物
            if np.linalg.norm(obstacle.position - [x,y,z]) <= obstacle.radius:
                break
            else:
                s += 1
        
        # 计算接近度
        closeness = np.clip(1-(s/self.sonar_range), 0, 1)
        return s, closeness

    def calculate_energy_reward(self):
        """
        计算能量消耗相关的奖励
        
        Returns:
            float: 能量奖励值
        """
        # 能量消耗惩罚系数 (可在配置中设置)
        energy_penalty_coeff = getattr(self, 'energy_penalty_coeff', 0.1)
        efficiency_reward_coeff = getattr(self, 'efficiency_reward_coeff', 0.2)
        
        # 基于当前功率消耗的惩罚
        power_penalty = (self.energy_consumption / 100.0) ** 2 * energy_penalty_coeff
        
        # 基于能量效率的奖励
        efficiency_reward = self.energy_efficiency * efficiency_reward_coeff
        
        # 总能量奖励
        energy_reward = efficiency_reward - power_penalty
        
        return energy_reward

    def compute_path_tracking_reward(self):
        """
        计算路径跟踪性能奖励（Safe RL框架）
        """
        # 横向误差奖励
        cross_track_reward = -(self.e**2) * getattr(self, 'k_cross_track', 1.0)

        # 航向误差奖励
        heading_reward = -(self.chi_error**2) * getattr(self, 'k_heading', 2.0)

        # 俯仰角误差奖励
        pitch_reward = -(self.upsilon_error**2) * getattr(self, 'k_pitch', 2.0)

        # 路径进度奖励
        if hasattr(self, 'prev_prog'):
            progress = max(0, self.prog - self.prev_prog)
            progress_reward = progress * getattr(self, 'k_progress', 5.0)
        else:
            progress_reward = 0.0
        self.prev_prog = self.prog

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def compute_completion_reward(self):
        """计算任务完成奖励"""
        # 检查是否到达目标
        if self.path:
            distance_to_target = np.linalg.norm(self.path.get_endpoint() - self.vessel.position)
            if distance_to_target < self.accept_rad:
                return getattr(self, 'completion_bonus', 100.0)
        return 0.0

    def compute_control_quality_reward(self, action):
        """计算控制品质奖励（平滑性）"""
        # 控制平滑性奖励
        smoothness_reward = 0.0
        if len(self.past_actions) > 0:
            action_change = np.linalg.norm(action - self.past_actions[-1])
            smoothness_reward = -action_change * getattr(self, 'k_smoothness', 0.1)

        # 控制效率奖励
        control_magnitude = np.sum(action**2)
        efficiency_reward = -control_magnitude * getattr(self, 'k_control_efficiency', 0.05)

        # 能量效率奖励（可选）
        energy_reward = 0.0
        if self.enable_energy_constraint:
            energy_reward = self.calculate_energy_reward()

        return smoothness_reward + efficiency_reward + energy_reward

    def compute_motion_stability_reward(self):
        """计算运动稳定性奖励（任务相关）"""
        # 姿态稳定性（任务相关，非安全约束）
        roll = self.vessel.roll
        pitch = self.vessel.pitch
        yaw_rate = self.vessel.angular_velocity[2]

        attitude_penalty = -(roll**2 + pitch**2) * getattr(self, 'k_attitude', 0.1)
        yaw_rate_penalty = -yaw_rate**2 * getattr(self, 'k_yaw_rate', 0.05)

        return attitude_penalty + yaw_rate_penalty

    def evaluate_safety_constraints(self, action):
        """
        评估安全约束（Safe RL框架）

        Args:
            action: 当前动作

        Returns:
            constraint_info: 约束信息字典
        """
        constraint_info = {
            'costs': {},
            'violations': {},
            'values': {},
            'thresholds': {}
        }

        # 1. 碰撞避免约束
        collision_result = self.evaluate_collision_constraint()
        constraint_info['costs']['collision'] = collision_result['cost']
        constraint_info['violations']['collision'] = collision_result['violation']
        constraint_info['values']['collision'] = collision_result['value']
        constraint_info['thresholds']['collision'] = collision_result['threshold']

        # 2. 能量约束（可选）
        if self.enable_energy_constraint:
            energy_result = self.evaluate_energy_constraint(action)
            constraint_info['costs']['energy'] = energy_result['cost']
            constraint_info['violations']['energy'] = energy_result['violation']
            constraint_info['values']['energy'] = energy_result['value']
            constraint_info['thresholds']['energy'] = energy_result['threshold']
        else:
            # 如果不启用能量约束，则不计算能量相关成本
            constraint_info['costs']['energy'] = 0.0
            constraint_info['violations']['energy'] = False
            constraint_info['values']['energy'] = {'current_power': 0.0, 'total_energy': 0.0}
            constraint_info['thresholds']['energy'] = {'max_power': float('inf'), 'energy_budget': float('inf')}

        # 3. 速度约束
        velocity_result = self.evaluate_velocity_constraint()
        constraint_info['costs']['velocity'] = velocity_result['cost']
        constraint_info['violations']['velocity'] = velocity_result['violation']
        constraint_info['values']['velocity'] = velocity_result['value']
        constraint_info['thresholds']['velocity'] = velocity_result['threshold']

        # 4. 姿态约束
        attitude_result = self.evaluate_attitude_constraint()
        constraint_info['costs']['attitude'] = attitude_result['cost']
        constraint_info['violations']['attitude'] = attitude_result['violation']
        constraint_info['values']['attitude'] = attitude_result['value']
        constraint_info['thresholds']['attitude'] = attitude_result['threshold']

        # 计算总体约束信息
        constraint_info['total_cost'] = sum(constraint_info['costs'].values())
        constraint_info['any_violation'] = any(constraint_info['violations'].values())
        constraint_info['violation_count'] = sum(constraint_info['violations'].values())

        return constraint_info

    def evaluate_collision_constraint(self):
        """评估碰撞避免约束"""
        safety_distance = getattr(self, 'safety_distance', 3.0)
        critical_distance = getattr(self, 'critical_distance', 1.5)

        if not self.nearby_obstacles:
            return {
                'cost': 0.0,
                'violation': False,
                'value': float('inf'),
                'threshold': safety_distance
            }

        # 计算到最近障碍物的距离
        min_distance = float('inf')
        for obstacle in self.nearby_obstacles:
            distance = (np.linalg.norm(obstacle.position - self.vessel.position) -
                       obstacle.radius)
            min_distance = min(min_distance, distance)

        # 约束函数: 距离应大于安全距离
        constraint_value = safety_distance - min_distance

        if min_distance >= safety_distance:
            cost = 0.0
        elif min_distance >= critical_distance:
            cost = constraint_value
        else:
            cost = constraint_value + 10.0 * np.exp(-min_distance)

        violation = min_distance < safety_distance

        return {
            'cost': cost,
            'violation': violation,
            'value': min_distance,
            'threshold': safety_distance
        }

    def evaluate_energy_constraint(self, action):
        """评估能量约束"""
        max_power = getattr(self, 'max_power', 200.0)
        energy_budget = getattr(self, 'energy_budget', 50000.0)

        # 计算当前功率消耗
        current_power = self.compute_power_consumption(action)

        # 瞬时功率约束
        power_constraint = current_power - max_power
        power_violation = current_power > max_power

        # 总能量约束
        total_energy = getattr(self, 'total_energy_consumed', 0.0)
        energy_constraint = total_energy - energy_budget
        energy_violation = total_energy > energy_budget

        # 组合cost
        total_cost = (max(0, power_constraint) * 1.0 +
                     max(0, energy_constraint) * 0.01)

        total_violation = power_violation or energy_violation

        return {
            'cost': total_cost,
            'violation': total_violation,
            'value': {'current_power': current_power, 'total_energy': total_energy},
            'threshold': {'max_power': max_power, 'energy_budget': energy_budget}
        }

    def compute_power_consumption(self, action):
        """计算功率消耗"""
        thrust = action[0]
        control_effort = np.linalg.norm(action[1:])

        base_power = 50.0
        propulsion_power = thrust**2 * 100.0
        control_power = control_effort**2 * 20.0

        return base_power + propulsion_power + control_power

    def evaluate_velocity_constraint(self):
        """评估速度约束"""
        max_speed = getattr(self, 'max_speed', 3.0)
        max_angular_velocity = getattr(self, 'max_angular_velocity', 0.5)

        # 线速度
        linear_velocity = np.linalg.norm(self.vessel.relative_velocity)
        speed_constraint = linear_velocity - max_speed
        speed_violation = linear_velocity > max_speed

        # 角速度
        angular_velocity = np.linalg.norm(self.vessel.angular_velocity)
        angular_constraint = angular_velocity - max_angular_velocity
        angular_violation = angular_velocity > max_angular_velocity

        cost = max(0, speed_constraint) + max(0, angular_constraint)
        violation = speed_violation or angular_violation

        return {
            'cost': cost,
            'violation': violation,
            'value': {'linear_velocity': linear_velocity, 'angular_velocity': angular_velocity},
            'threshold': {'max_speed': max_speed, 'max_angular_velocity': max_angular_velocity}
        }

    def evaluate_attitude_constraint(self):
        """评估姿态约束"""
        max_roll = getattr(self, 'max_roll', np.pi/3)
        max_pitch = getattr(self, 'max_pitch', np.pi/4)

        roll = abs(self.vessel.roll)
        pitch = abs(self.vessel.pitch)

        roll_constraint = roll - max_roll
        pitch_constraint = pitch - max_pitch

        cost = max(0, roll_constraint) + max(0, pitch_constraint)
        violation = (roll > max_roll) or (pitch > max_pitch)

        return {
            'cost': cost,
            'violation': violation,
            'value': {'roll': roll, 'pitch': pitch},
            'threshold': {'max_roll': max_roll, 'max_pitch': max_pitch}
        }

    def penalize_obstacle_closeness(self):
        """
        计算避障奖励
        基于传感器读数计算障碍物接近度的惩罚
        
        Returns:
            reward_colav: 避障奖励（负值表示惩罚）
        """
        reward_colav = 0
        sensor_suite_correction = 0
        gamma_c = self.sonar_range/2
        epsilon = 0.05
        epsilon_closeness = 0.05
        
        # 计算传感器扫描角度
        horizontal_angles = np.linspace(-self.sensor_span[0]/2, self.sensor_span[0]/2, self.sensor_suite[0])
        vertical_angles = np.linspace(-self.sensor_span[1]/2, self.sensor_span[1]/2, self.sensor_suite[1])
        
        # 对每个传感器方向计算惩罚
        for i, horizontal_angle in enumerate(horizontal_angles):
            horizontal_factor = (1-(abs(horizontal_angle)/horizontal_angles[-1]))
            for j, vertical_angle in enumerate(vertical_angles):
                vertical_factor = (1-(abs(vertical_angle)/vertical_angles[-1]))
                beta = vertical_factor*horizontal_factor + epsilon
                sensor_suite_correction += beta
                # 距离越近惩罚越大
                reward_colav += (beta*(1/(gamma_c*max(1-self.sensor_readings[j,i], epsilon_closeness)**2)))**2
        
        return - reward_colav / sensor_suite_correction

    def plot3D(self, wps_on=True):
        """
        保持向后兼容性的3D绘图方法
        
        Args:
            wps_on: 是否显示航点
            
        Returns:
            ax: matplotlib 3D轴对象
        """
        from gym_ocean.utils.visualization import plot_3d_environment
        return plot_3d_environment(self.path, self.obstacles, wps_on)










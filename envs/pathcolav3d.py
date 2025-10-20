import numpy as np
import gymnasium as gym
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import geomutils as geom
import matplotlib.pyplot as plt

from objects.auv3d import AUV3D
from objects.current3d import Current
from objects.QPMI import QPMI, generate_random_waypoints
from objects.path3d import Path3D
from objects.obstacle3d import Obstacle
from utils.controllers import PI, PID
from utils.visualization import EnvironmentVisualizer

# 导入新的组件模块
from .components import (
    ObservationManager,
    SensorSystem,
    EnergyMonitor,
    RewardCalculator,
    ConstraintEvaluator
)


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
        self.enable_energy_constraint = getattr(self, 'enable_energy_constraint', True)

        # 初始化组件模块
        self.observation_manager = ObservationManager(env_config)
        self.sensor_system = SensorSystem(env_config)
        self.energy_monitor = EnergyMonitor(env_config) if self.enable_energy_constraint else None
        self.reward_calculator = RewardCalculator(env_config)
        self.constraint_evaluator = ConstraintEvaluator(env_config)

        # 获取观测空间维度
        self.n_observations = self.observation_manager.get_observation_space_size()

        # 定义动作空间：推力、舵角和升降舵角度
        self.action_space = gym.spaces.Box(low=np.array([0, -1, -1], dtype=np.float32),
                                           high=np.array([1, 1, 1], dtype=np.float32),
                                           dtype=np.float32)

        # 定义观测空间：所有观测值都归一化到[-1, 1]
        self.observation_space = gym.spaces.Box(low=np.array([-1]*self.n_observations, dtype=np.float32),
                                                high=np.array([1]*self.n_observations, dtype=np.float32),
                                                dtype=np.float32)

        self.scenario = scenario

        # 延迟导入 ScenarioGenerator 以避免循环引用
        from .scenarios import ScenarioGenerator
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

        # 重置组件模块
        self.reward_calculator.reset()
        if self.energy_monitor is not None:
            self.energy_monitor.reset()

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
        if self.energy_monitor is not None:
            self.energy_monitor.update(self.vessel, self.prog, self.path.length if self.path else 0)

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
        done, step_reward, reward_components = self.step_reward(action)

        # 计算安全约束
        constraint_info = self.constraint_evaluator.evaluate_all_constraints(
            self.vessel,
            self.sensor_system.get_nearby_obstacles(),
            action,
            self.energy_monitor
        )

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
        # 更新传感器读数（声纳数据）
        if self.total_t_steps % self.sensor_system.update_sensor_step == 0:
            self.sensor_system.update_nearby_obstacles(self.vessel, self.obstacles)
            self.sensor_system.update_sensor_readings(self.vessel)

        # 使用观测管理器生成观测向量
        obs = self.observation_manager.observe(
            self.vessel,
            nu_c,
            self.chi_error,
            self.upsilon_error,
            self.sensor_system.get_sensor_readings(),
            self.total_t_steps,
            self.energy_monitor
        )

        return obs

    def step_reward(self, action):
        """
        计算纯任务性能奖励函数（Safe RL框架）

        奖励只关注路径跟踪性能，安全约束在constraint系统中处理

        Args:
            action: 执行的动作

        Returns:
            done: 是否结束回合
            step_reward: 即时奖励
            reward_components: 奖励分量字典
        """
        done = False

        # 使用奖励计算器计算奖励
        step_reward, reward_components = self.reward_calculator.compute_step_reward(
            self.vessel,
            self.path,
            self.e,
            self.chi_error,
            self.upsilon_error,
            self.prog,
            action,
            self.past_actions,
            self.energy_monitor
        )

        self.reward += step_reward

        # 检查碰撞
        self.collided = self.sensor_system.check_collision(self.vessel)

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
                print(np.round(self.sensor_system.get_sensor_readings(), 2))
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


    def update_moving_obstacles(self):
        """
        更新所有移动障碍物的位置
        """
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
                obstacle.update(self.step_size)

    def plot3D(self, wps_on=True):
        """
        保持向后兼容性的3D绘图方法
        
        Args:
            wps_on: 是否显示航点
            
        Returns:
            ax: matplotlib 3D轴对象
        """
        from utils.visualization import plot_3d_environment
        return plot_3d_environment(self.path, self.obstacles, wps_on)










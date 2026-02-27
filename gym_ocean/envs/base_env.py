"""
Base AUV environment.

提供各任务环境共享的通用功能：
- 载具与动力学更新
- 观测、传感器与能量监控
- 海流模拟、碰撞检测
- 回合管理

子类实现任务相关的重置、步进、状态构建、终止判断和奖励计算逻辑。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..config import Config, EnvironsConfig, get_environs_preset
from ..vehicles import create_vehicle, get_vehicle_info
from .components import (
    AutoThrustController,
    ConstraintEvaluator,
    EnergyMonitor,
    SensorSystem,
    TerminationTracker,
    ThrustControlMode,
)
from .components.collision_detector import CollisionDetector


class BaseAUVEnv(gym.Env, ABC):
    """AUV 环境基类，处理通用仿真与回合流程。"""

    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 10,
    }

    # 子类需设置 task_name
    task_name: str = ""

    def __init__(
        self,
        env_config: Optional[Config] = None,
        render_mode: Optional[str] = None,
    ):
        """
        构造环境：从 Config 初始化所有子系统。

        参数说明：
        - env_config：Config 实例，包含所有环境配置
        - render_mode：human/rgb_array，存在时初始化可视化器

        示例：
            from gym_ocean.config import load_env_config
            config = load_env_config('path_following/default')
            env = AUVEnv(env_config=config, render_mode='human')
        """
        # 如果未提供 env_config，使用默认配置
        if env_config is None:

            env_config = Config()

        self._env_config = env_config
        thrust_mode = env_config.thrust_mode

        super().__init__()
        self.render_mode = render_mode

        # 渲染器 - 延迟初始化，等待 bounds 计算完成
        self.renderer = None
        self._render_mode_pending = render_mode

        # 推力模式校验
        if not ThrustControlMode.is_valid(thrust_mode):
            raise ValueError(
                f"Invalid thrust_mode: {thrust_mode}. "
                f"Must be '{ThrustControlMode.MANUAL}' or '{ThrustControlMode.AUTO}'"
            )
        self.thrust_mode = thrust_mode

        # 海洋环境配置 (地形、洋流)
        if env_config.env is not None:
            self._environs_config = env_config.env
        else:
            self._environs_config = EnvironsConfig()

        # 任务配置 (路径、障碍物、任务特定参数)
        from ..config import TaskConfig
        if env_config.task_config is not None:
            self._task_config = env_config.task_config
        else:
            self._task_config = TaskConfig()

        # 通用组件
        self._initialize_vehicle()
        self._initialize_physics()
        self._initialize_observation_system()
        self._initialize_thrust_controller()
        
        # 导航组件占位符（由子类初始化）
        self.path_follower = None
        self.trajectory_tracker = None
        self.waypoint_manager = None
        self.trajectory = None

        # 观测/动作空间
        self._setup_spaces()

        # 世界状态占位符
        self._environs = None
        self.path = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0
        self.bounds = None  # 计算后的边界

    # ---------- 初始化 ----------
    def _initialize_vehicle(self) -> None:
        """根据配置创建载具实例并缓存基础信息。"""
        vehicle_type = self._env_config.vehicle_type
        vehicle_config = {'step_size': self._env_config.step_size}

        self.vehicle = create_vehicle(
            vehicle_type=vehicle_type,
            config=vehicle_config
        )

        info = get_vehicle_info(vehicle_type)
        if hasattr(self, '_verbose') and self._verbose:
            print(
                f"Initialized {info['name']} "
                f"(mass={info['mass']}kg, length={info['length']}m)"
            )

    def _initialize_physics(self) -> None:
        """初始化仿真计数器、奖励下界和碰撞检测器。"""
        self._max_steps = self._env_config.max_steps
        self._min_reward = self._env_config.min_reward
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count = 0
        self._success_count = 0

        self.collision_detector = CollisionDetector(
            vehicle_radius=self.vehicle.config.safety_radius
        )
        
        # 终止原因追踪器
        self.termination_tracker = TerminationTracker(verbose=False)


    def _initialize_observation_system(self) -> None:
        """初始化传感器、能量监控与约束评估组件。

        注意：观测空间与观测向量由各子任务环境自行管理，
        此处不再创建统一的 ObservationManager。
        """
        cfg = self._env_config
        self.sensor_system = SensorSystem(cfg)

        if cfg.energy_enabled:
            self.energy_monitor = EnergyMonitor(cfg)
        else:
            self.energy_monitor = None

        self.constraint_evaluator = ConstraintEvaluator(cfg)

    def _initialize_thrust_controller(self) -> None:
        """在自动推力模式下创建前馈+PI 推力控制器。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            cfg = self._env_config
            tc = cfg.task_config or {}
            cruise_speed = tc.get('cruise_speed', 1.5) if isinstance(tc, dict) else getattr(tc, 'cruise_speed', 1.5)
            thrust_config = {
                'cruise_speed': cruise_speed,
                'Kp': cfg.auto_thrust.get('Kp', 2.0),
                'Ki': cfg.auto_thrust.get('Ki', 1.5),
                'step_size': cfg.step_size,
            }
            self.thrust_controller = AutoThrustController(thrust_config)
        else:
            self.thrust_controller = None

    def _setup_spaces(self) -> None:
        """
        配置动作空间。
        
        - 自动推力：动作只包含俯仰/偏航指令，推力由控制器补全
        - 手动推力：动作包含推力+两个角度控制通道
        
        注意：观测空间由子类在 __init__ 中定义。
        """
        if self.thrust_mode == ThrustControlMode.AUTO:
            self.action_space = gym.spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            self.action_space = gym.spaces.Box(
                low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        
        # 观测空间占位符，由子类设置
        self.observation_space = None

    # ---------- 核心流程 ----------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境：
        1) 设定随机种子，生成世界（地形、障碍、海流）
        2) 重置载具、导航器、推力控制器
        3) 调用任务特定初始化，返回首帧观测与元信息
        """
        if seed is not None:
            np.random.seed(seed)
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
            self._environs_config.seed = seed

        # 生成海洋环境（地形、洋流、边界由 environs_config 配置）
        self._environs = self._environs_config.generate()
        # 动态障碍物由任务层(Task)管理，这里初始化为空
        self.obstacles = []
        self.current = self._environs.current
        self.terrain = self._environs.terrain
        self.bounds = self._environs.bounds

        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count += 1
        self.current_time = 0.0
        
        # 重置终止追踪器（重要：必须在每个episode开始时重置）
        self.termination_tracker.reset()

        if self.path_follower is not None:
            self.path_follower.reset()
        if self.trajectory_tracker is not None:
            self.trajectory_tracker.reset()

        if self.thrust_controller is not None:
            self.thrust_controller.reset()

        # 先执行任务特定初始化（设置目标位置、生成路径/轨迹等）
        task_info = self._task_reset()

        # 然后初始化 vehicle 状态（可以使用任务特定信息）
        initial_state = self._initialize_vehicle_state()
        self.vehicle.reset(initial_state)

        if self.energy_monitor:
            self.energy_monitor.reset()
        self.sensor_system.reset()

        # 更新传感器以获取正确的首帧观测
        self.sensor_system.update_nearby_obstacles(self.vehicle, self.obstacles)
        self.sensor_system.update_sensor_readings(self.vehicle)

        observation = self._get_observation()

        # 延迟初始化渲染器（在 bounds 计算完成后）
        if self._render_mode_pending is not None and self.renderer is None:
            self._initialize_renderer()

        if self.renderer is not None:
            self.renderer.reset()

        info = {
            'task': task_info,
            'bounds': self.bounds.to_dict() if self.bounds else None,
        }
        return observation, info

    def _initialize_renderer(self) -> None:
        """初始化渲染器，使用计算后的 bounds。"""
        render_mode = self._render_mode_pending
        if render_mode in ('pyvista', 'pyvista_human', 'pyvista_rgb', 'human', 'rgb_array'):
            from ..visualization.renderers import PyVistaRenderer
            self.renderer = PyVistaRenderer(
                render_mode='human' if render_mode not in ('pyvista_rgb', 'rgb_array') else 'rgb_array',
                off_screen=(render_mode in ('pyvista_rgb', 'rgb_array')),
                bounds=self.bounds,
            )

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        单步仿真流程：
        - 处理动作（自动推力模式会扩展为完整推力指令）
        - 驱动动态场景（移动障碍、海流）、积分动力学
        - 刷新传感器、碰撞检测、任务逻辑与奖励
        - 依据任务/基础规则判定终止或截断
        """
        full_action, action_for_reward = self._prepare_action(action)
        current_velocity = self._simulate_current()
        self._update_moving_obstacles(current_velocity)

        dt = self._env_config.step_size
        self.vehicle.step(full_action, dt, current_velocity)
        self.current_time += dt

        if not np.isfinite(self.vehicle.state).all():
            observation = self._get_observation()
            return observation, -100.0, False, True, {
                'truncated_reason': 'numerical_instability'
            }

        self._update_sensors()

        collision_info = self.collision_detector.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain
        )

        base_state_for_task = self._build_base_state(collision_info)
        progress, task_step_info = self._task_step_with_info(base_state_for_task)

        if self.energy_monitor is not None:
            path_length = self.path.length if self.path is not None else 0.0
            self.energy_monitor.update(self.vehicle, progress, path_length)

        base_state = self._build_base_state(collision_info)
        task_state = self._build_task_state(base_state, progress, task_step_info)
        state_dict = {**base_state, **task_state}

        # 计算奖励（子类实现）
        reward, reward_info = self._compute_reward(state_dict, action_for_reward)

        observation = self._get_observation()

        self._step_count += 1
        self._cumulative_reward += reward
        self._last_action = full_action.copy()

        # 使用子类实现的终止判断
        terminated = self._is_terminated(state_dict)
        truncated = self._is_truncated(state_dict)

        info = {
            'rewards': reward_info,
            'collision': collision_info,
            'progress': progress,
            **task_step_info,
        }

        if self.thrust_mode == ThrustControlMode.AUTO:
            info['thrust_controller'] = self.thrust_controller.get_info()

        if terminated or truncated:
            success = terminated and not collision_info['collided']
            if success:
                self._success_count += 1
            info['episode'] = {
                'episode': self._episode_count,
                'steps': self._step_count,
                'reward': self._cumulative_reward,
                'success': success,
                'success_rate': self._success_count / max(1, self._episode_count),
            }
            
            # 添加详细终止信息（如果环境支持）
            if hasattr(self, 'get_termination_info'):
                termination_info = self.get_termination_info()
                info['termination'] = termination_info
                info['episode']['termination_reason'] = termination_info.get('reason', 'unknown')

        return observation, reward, terminated, truncated, info

    # ---------- 通用子流程 ----------
    def _prepare_action(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """根据推力模式补全/裁剪动作，并返回奖励计算使用的原始动作。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            full_action = self.thrust_controller.augment_action(action, self.vehicle)
            action_for_reward = action
        else:
            full_action = action
            action_for_reward = action

        return self.vehicle.validate_action(full_action), action_for_reward

    def _update_moving_obstacles(self, current_velocity: Optional[np.ndarray] = None) -> None:
        """
        驱动可移动障碍物更新位置，保持碰撞检测一致性。
        
        对于 CURRENT_DRIFT 类型的障碍物，会传递当前位置的洋流速度。
        
        Args:
            current_velocity: 当前洋流速度（可选），用于漂浮物的洋流耦合
        """
        dt = self._env_config.step_size
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
                # 为漂浮物设置洋流速度
                if current_velocity is not None and hasattr(obstacle, 'set_current_velocity'):
                    # 获取障碍物位置的洋流速度
                    if self.current is not None:
                        obs_current = self.current(
                            np.concatenate([obstacle.position, np.zeros(9)])
                        )
                        obstacle.set_current_velocity(obs_current[:3])
                obstacle.update(dt)

    def _simulate_current(self) -> np.ndarray:
        """推进海流模型并返回当前位置的 6D 流速矢量。"""
        if self.current is not None:
            if hasattr(self.current, 'simulate_step'):
                self.current.simulate_step()
            elif hasattr(self.current, 'sim'):
                self.current.sim()
            return self.current(self.vehicle.state)
        return np.zeros(6)

    def _update_sensors(self) -> None:
        """按设定频率刷新传感器数据及邻近障碍信息。"""
        update_freq = self.sensor_system.update_sensor_step
        if self._step_count % update_freq == 0:
            self.sensor_system.update_nearby_obstacles(self.vehicle, self.obstacles)
            self.sensor_system.update_sensor_readings(self.vehicle)

    def _build_base_state(self, collision_info: dict) -> Dict[str, Any]:
        """构建任务共享的基础状态字典，包含动力学、碰撞与能耗信息。"""
        dt = self._env_config.step_size
        state_dict: Dict[str, Any] = {
            'position': self.vehicle.position,
            'velocity': self.vehicle.velocity,
            'attitude': self.vehicle.attitude,
            'collided': collision_info.get('collided', False),
            'closest_obstacle_distance': collision_info.get('closest_distance', float('inf')),
            'seafloor_collision': collision_info.get('seafloor_collision', False),
            'seafloor_clearance': collision_info.get('seafloor_clearance', float('inf')),
            'time_progress': self.current_time,
            'roll': self.vehicle.roll,
            'roll_rate': self.vehicle.angular_velocity[0],
            'yaw_rate': self.vehicle.angular_velocity[2] if hasattr(self.vehicle, 'angular_velocity') else 0.0,
            'dt': dt,
        }

        sensor_readings = self.sensor_system.get_sensor_readings()
        if sensor_readings is not None:
            state_dict['sensor_readings'] = sensor_readings

        if self.energy_monitor is not None:
            power = self.energy_monitor.get_current_power()
            efficiency = self.energy_monitor.get_energy_efficiency()
            state_dict['power'] = power
            state_dict['energy_step'] = power * dt
            state_dict['energy_efficiency'] = efficiency
        else:
            power = getattr(self.vehicle, 'power_consumption', 0.0)
            state_dict['power'] = power
            state_dict['energy_step'] = power * dt

        return state_dict

    def _task_step_with_info(
        self,
        state_dict: Dict[str, Any]
    ) -> Tuple[float, Dict[str, Any]]:
        """兼容 _task_step 返回值（仅进度或进度+info）。"""
        result = self._task_step(state_dict)
        if isinstance(result, tuple):
            progress, info = result
        else:
            progress, info = result, {}
        return progress, info

    def _check_base_truncation(self, state_dict: Dict[str, Any] = None) -> bool:
        """基础截断条件：碰撞、步数超限、累积奖励过低、姿态超限。
        
        Args:
            state_dict: 状态字典，包含碰撞检测结果。如果提供，将检查碰撞终止。
        """
        tracker = self.termination_tracker
        
        # 0. 碰撞检测（如果提供了 state_dict）
        if state_dict is not None:
            if tracker.check_collision(state_dict):
                return True
        
        # 1. 步数超限
        if self._step_count >= self._max_steps:
            tracker.check_step_limit(self._step_count, self._max_steps)
            return True
        
        # 2. 累积奖励过低
        if self._cumulative_reward < self._min_reward:
            tracker.check_reward_threshold(self._cumulative_reward, self._min_reward)
            return True
        
        # 3. 姿态超限检查（防止万向锁奇异性）
        # 默认限制：roll 60°, pitch 70°（接近垂直时动力学模型奇异）
        max_roll = 1.05  # ~60°
        max_pitch = 1.22  # ~70°
        if hasattr(self, '_task_config') and self._task_config is not None:
            extra = getattr(self._task_config, 'extra', {}) or {}
            max_roll = extra.get('max_roll', max_roll)
            max_pitch = extra.get('max_pitch', max_pitch)
        
        roll = abs(self.vehicle.roll) if hasattr(self.vehicle, 'roll') else 0.0
        pitch = abs(self.vehicle.pitch) if hasattr(self.vehicle, 'pitch') else 0.0
        if roll > max_roll or pitch > max_pitch:
            tracker.check_attitude(roll, pitch, max_roll, max_pitch)
            return True
        
        return False


    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 vehicle 状态，由子类实现。
        
        返回 12 维状态向量：
        - [0:3] 位置 (x, y, z)
        - [3:6] 姿态 (roll, pitch, yaw)
        - [6:9] 线速度 (u, v, w)
        - [9:12] 角速度 (p, q, r)
        """

    @abstractmethod
    def _task_reset(self) -> Dict[str, Any]:
        """任务特定的 reset 逻辑，返回任务信息。"""

    @abstractmethod
    def _task_step(self, state_dict: Dict[str, Any]) -> Any:
        """任务特定的 step 逻辑，返回 progress 或 (progress, info)。"""

    @abstractmethod
    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务相关的状态字段供奖励和任务判定使用。"""

    @abstractmethod
    def _get_observation(self) -> np.ndarray:
        """构建观测向量，由子类完全控制。"""

    @abstractmethod
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算奖励，返回 (reward, info_dict)。"""

    @abstractmethod
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """判断是否成功终止（任务完成）。"""

    @abstractmethod
    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """判断是否截断（失败或超时）。"""

    def _compute_cost(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算约束成本（用于 Safe RL）。
        
        使用 constraint_evaluator 评估所有安全约束，返回总成本和详细信息。
        子类可覆盖以添加任务特定约束。
        
        Returns:
            (total_cost, cost_info_dict)
        """
        # 使用 constraint_evaluator 评估约束
        constraint_info = self.constraint_evaluator.evaluate_all_constraints(
            vessel=self.vehicle,
            nearby_obstacles=self.obstacles,
            action=action,
            energy_monitor=self.energy_monitor
        )
        
        # 构建返回信息
        info = {}
        for name, cost in constraint_info['costs'].items():
            info[name] = cost
        
        # 添加碰撞状态（来自 state_dict）
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            info['collision_event'] = 1.0
            constraint_info['total_cost'] += 1.0
        else:
            info['collision_event'] = 0.0
        
        info['total'] = constraint_info['total_cost']
        info['any_violation'] = constraint_info['any_violation']
        info['violation_count'] = constraint_info['violation_count']
        
        return constraint_info['total_cost'], info

    # ---------- 工具 ----------
    def render(self) -> Optional[np.ndarray]:
        if self.renderer is None:
            return None

        self.renderer.update(self, self._last_action)
        return self.renderer.render(self)

    def close(self) -> None:
        if hasattr(self, 'renderer') and self.renderer is not None:
            self.renderer.close()
        super().close()

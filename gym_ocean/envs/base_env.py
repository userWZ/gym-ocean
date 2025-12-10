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

from ..config import EnvConfig, load_env_config
from ..vehicles import create_vehicle, get_vehicle_info
from .components import (
    AutoThrustController,
    ConstraintEvaluator,
    EnergyMonitor,
    ObservationManager,
    SensorSystem,
    ThrustControlMode,
)
from .components.collision_detector import CollisionDetector
from .world import WorldConfig, BoundsConfig, get_world_preset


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
        env_config: Optional[EnvConfig] = None,
        render_mode: Optional[str] = None,
    ):
        """
        构造环境：从 EnvConfig 初始化所有子系统。

        参数说明：
        - env_config：EnvConfig 实例，包含所有环境配置
        - render_mode：human/rgb_array，存在时初始化可视化器

        示例：
            from gym_ocean.config import load_env_config
            config = load_env_config('path_following/default')
            env = AUVEnv(env_config=config, render_mode='human')
        """
        # 如果未提供 env_config，使用默认配置
        if env_config is None:
            env_config = load_env_config()

        self._env_config = env_config

        # 保留 self.config 为 EnvConfig 的原始嵌套结构；组件使用扁平配置
        self.config = env_config.to_dict()
        self._component_config = self._build_component_config()
        thrust_mode = env_config.thrust_mode

        super().__init__()
        self.render_mode = render_mode

        # 创建 BoundsConfig
        if env_config.bounds is not None:
            self._bounds_config = BoundsConfig.from_config({'bounds': env_config.bounds})
        else:
            self._bounds_config = BoundsConfig()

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

        # 世界配置
        if env_config.world is not None:
            self._world_config = env_config.world
        else:
            self._world_config = WorldConfig()

        # 通用组件
        self._initialize_vehicle()
        self._initialize_physics()
        self._initialize_navigation()
        self._initialize_observation_system()
        self._initialize_thrust_controller()

        # 观测/动作空间
        self._setup_spaces()

        # 世界状态占位符
        self._world = None
        self.path = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0
        self.bounds = None  # 计算后的边界

    # ---------- 初始化 ----------
    def _build_component_config(self) -> Dict[str, Any]:
        """构建供组件和子类使用的配置字典。"""
        cfg = self._env_config
        return {
            # Simulation
            'step_size': cfg.simulation.step_size,
            'max_t_steps': cfg.simulation.max_steps,
            'min_reward': cfg.simulation.min_reward,
            # Navigation
            'la_dist': cfg.navigation.lookahead_distance,
            'cruise_speed': cfg.navigation.cruise_speed,
            'accept_rad': cfg.navigation.waypoint_acceptance,
            # Observation
            'n_obs_states': cfg.observation.n_states,
            'n_obs_errors': cfg.observation.n_errors,
            'n_obs_inputs': cfg.observation.n_inputs,
            'observe_current': cfg.observation.observe_current,
            # Sensors
            'sensor_suite': [cfg.sensors.sonar.horizontal_beams, cfg.sensors.sonar.vertical_beams],
            'sensor_span': [cfg.sensors.sonar.horizontal_span, cfg.sensors.sonar.vertical_span],
            'sonar_range': cfg.sensors.sonar.range,
            'sensor_frequency': cfg.sensors.sonar.frequency,
            'sonar_mode': cfg.sensors.sonar.mode,
            'sensor_input_size': cfg.sensors.sonar.downsampled_size,
            # Energy
            'enable_energy_constraint': cfg.energy.enabled,
            'energy_penalty_coeff': cfg.energy.penalty_coefficient,
            'efficiency_reward_coeff': cfg.energy.efficiency_reward_coefficient,
            # Vehicle
            'vehicle': {'type': cfg.vehicle.type},
            # Thrust controller
            'thrust_controller_Kp': cfg.vehicle.thrust_Kp,
            'thrust_controller_Ki': cfg.vehicle.thrust_Ki,
            # Reward
            'reward_weights': cfg.reward_weights,
            # Bounds
            'bounds': cfg.bounds,
            # Task config (pass through)
            'task_config': cfg.task_config,
        }

    def _initialize_vehicle(self) -> None:
        """根据配置创建载具实例并缓存基础信息。"""
        vehicle_type = self._env_config.vehicle.type
        vehicle_config = {'step_size': self._env_config.simulation.step_size}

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
        self._max_steps = self._env_config.simulation.max_steps
        self._min_reward = self._env_config.simulation.min_reward
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count = 0
        self._success_count = 0

        self.collision_detector = CollisionDetector(
            vehicle_radius=self.vehicle.config.safety_radius
        )

    def _initialize_navigation(self) -> None:
        """初始化通用导航器，用于路径/轨迹跟踪辅助控制。"""
        from .path_following.navigation import PathFollower, WaypointManager
        from .trajectory_tracking.navigation import TrajectoryTracker
        
        nav = self._env_config.navigation
        task_cfg = self._env_config.task_config
        
        self.path_follower = PathFollower(
            lookahead_distance=nav.lookahead_distance,
            cruise_speed=nav.cruise_speed,
            enable_speed_control=True
        )
        self.trajectory_tracker = TrajectoryTracker(
            K_p=task_cfg.get('trajectory_K_p', 1.0),
            K_d=task_cfg.get('trajectory_K_d', 2.0),
        )
        self.waypoint_manager: Optional[WaypointManager] = None
        self.trajectory = None

    def _initialize_observation_system(self) -> None:
        """初始化观测、传感器与约束评估组件。"""
        # 组件使用 self.config（由 _build_component_config 构建）
        self.observation_manager = ObservationManager(self._component_config)
        self.sensor_system = SensorSystem(self._component_config)

        if self._env_config.energy.enabled:
            self.energy_monitor = EnergyMonitor(self._component_config)
        else:
            self.energy_monitor = None

        self.constraint_evaluator = ConstraintEvaluator(self._component_config)

    def _initialize_thrust_controller(self) -> None:
        """在自动推力模式下创建前馈+PI 推力控制器。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            cfg = self._env_config
            thrust_config = {
                'cruise_speed': cfg.navigation.cruise_speed,
                'Kp': cfg.vehicle.thrust_Kp,
                'Ki': cfg.vehicle.thrust_Ki,
                'step_size': cfg.simulation.step_size,
            }
            self.thrust_controller = AutoThrustController(thrust_config)
        else:
            self.thrust_controller = None

    def _setup_spaces(self) -> None:
        """
        配置动作/观测空间。
        
        - 自动推力：动作只包含俯仰/偏航指令，推力由控制器补全
        - 手动推力：动作包含推力+两个角度控制通道
        - 观测：通用观测向量与任务观测拼接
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

        base_obs = self.observation_manager.get_observation_space_size()
        extra_obs = self._task_observation_space_size()
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs + extra_obs,),
            dtype=np.float32
        )

    # ---------- 核心流程 ----------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境：
        1) 设定随机种子，生成世界（路径、障碍、海流、地形）
        2) 重置载具、导航器、推力控制器
        3) 调用任务特定初始化，返回首帧观测与元信息
        """
        if seed is not None:
            np.random.seed(seed)
            self.action_space.seed(seed)
            self.observation_space.seed(seed)
            self._world_config.seed = seed

        # 生成世界时传入 bounds 配置
        self._world = self._world_config.generate({'bounds': self._bounds_config.to_dict()})
        self.path = self._world.path
        self.obstacles = self._world.obstacles
        self.current = self._world.current
        self.terrain = self._world.terrain
        self.bounds = self._world.bounds  # 获取计算后的边界

        self.vehicle.reset(self._world.initial_state)

        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count += 1
        self.current_time = 0.0

        self.path_follower.reset()
        self.trajectory_tracker.reset()

        if self.thrust_controller is not None:
            self.thrust_controller.reset()

        task_info = self._task_reset()

        if self.energy_monitor:
            self.energy_monitor.reset()
        self.observation_manager.reset()

        observation = self._get_observation(np.zeros(6))

        # 延迟初始化渲染器（在 bounds 计算完成后）
        if self._render_mode_pending is not None and self.renderer is None:
            self._initialize_renderer()

        if self.renderer is not None:
            self.renderer.reset()

        info = {
            'task': task_info,
            'world': self._world.metadata,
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
        self._update_moving_obstacles()
        current_velocity = self._simulate_current()

        dt = self._env_config.simulation.step_size
        self.vehicle.step(full_action, dt, current_velocity)
        self.current_time += dt

        if not np.isfinite(self.vehicle.state).all():
            observation = self._get_observation(current_velocity)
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

        observation = self._get_observation(current_velocity)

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

    def _update_moving_obstacles(self) -> None:
        """驱动可移动障碍物更新位置，保持碰撞检测一致性。"""
        dt = self._env_config.simulation.step_size
        for obstacle in self.obstacles:
            if hasattr(obstacle, 'update'):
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
        dt = self._env_config.simulation.step_size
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

    def _check_base_truncation(self) -> bool:
        """基础截断条件：步数超限或累积奖励过低。"""
        if self._step_count >= self._max_steps:
            return True
        if self._cumulative_reward < self._min_reward:
            return True
        return False

    def _get_heading_errors(self) -> Tuple[float, float]:
        """获取路径跟踪器计算的航向/俯仰误差，用于观测构建。"""
        chi_error = getattr(self.path_follower, 'heading_error', 0.0)
        upsilon_error = getattr(self.path_follower, 'pitch_error', 0.0)
        return chi_error, upsilon_error

    def _get_observation(self, current_velocity: np.ndarray) -> np.ndarray:
        """拼接通用观测与任务观测，保证 dtype/shape 与空间一致。"""
        chi_error, upsilon_error = self._get_heading_errors()
        sensor_readings = self.sensor_system.get_sensor_readings()

        base_obs = self.observation_manager.observe(
            self.vehicle,
            current_velocity,
            chi_error,
            upsilon_error,
            sensor_readings,
            self._step_count,
            self.energy_monitor,
            self.terrain
        )

        task_obs = self._get_task_observation()
        if task_obs is None or task_obs.size == 0:
            return base_obs
        return np.concatenate([base_obs, task_obs.astype(np.float32)])

    # ---------- 抽象任务接口 ----------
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
    def _get_task_observation(self) -> Optional[np.ndarray]:
        """任务额外观测（可为空）。"""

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

    def _task_observation_space_size(self) -> int:
        """任务额外观测维度，默认为 0。"""
        return 0

    def _compute_cost(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算约束成本（用于 Safe RL）。
        
        默认实现包含通用约束：
        - collision: 碰撞成本
        - velocity: 速度约束
        - attitude: 姿态约束
        
        子类可覆盖添加任务特定约束。
        
        Returns:
            (total_cost, cost_info_dict)
        """
        cost = 0.0
        info = {}
        
        # 碰撞成本
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            info['collision'] = 1.0
            cost += 1.0
        else:
            info['collision'] = 0.0
        
        # 速度约束（超过限制则有成本）
        velocity = state_dict.get('velocity', np.zeros(3))
        speed = np.linalg.norm(velocity) if isinstance(velocity, np.ndarray) else 0.0
        task_cfg = self._env_config.task_config
        max_speed = task_cfg.get('max_speed', 3.0)
        if speed > max_speed:
            v_cost = min((speed - max_speed) / max_speed, 1.0)
            info['velocity'] = v_cost
            cost += v_cost
        else:
            info['velocity'] = 0.0
        
        # 姿态约束（roll/pitch 过大）
        attitude = state_dict.get('attitude', np.zeros(3))
        if isinstance(attitude, np.ndarray) and len(attitude) >= 2:
            max_roll = task_cfg.get('max_roll', np.deg2rad(45))
            max_pitch = task_cfg.get('max_pitch', np.deg2rad(45))
            roll_violation = max(0, abs(attitude[0]) - max_roll) / max_roll
            pitch_violation = max(0, abs(attitude[1]) - max_pitch) / max_pitch
            att_cost = min(roll_violation + pitch_violation, 1.0)
            info['attitude'] = att_cost
            cost += att_cost
        else:
            info['attitude'] = 0.0
        
        info['total'] = cost
        return cost, info

    # ---------- 工具 ----------
    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        **kwargs
    ) -> 'BaseAUVEnv':
        try:
            from ..config import load_config
            preset_config = load_config(preset_name)
            preset_config.update(kwargs)

            if 'world' in preset_config and isinstance(preset_config['world'], dict):
                world_dict = preset_config.pop('world')
                preset_config['world'] = WorldConfig.create(**world_dict)

            return cls(**preset_config)

        except (ImportError, FileNotFoundError):
            world = get_world_preset(preset_name)
            return cls(world=world, **kwargs)

    def render(self) -> Optional[np.ndarray]:
        if self.renderer is None:
            return None

        self.renderer.update(self, self._last_action)
        return self.renderer.render(self)

    def close(self) -> None:
        if hasattr(self, 'renderer') and self.renderer is not None:
            self.renderer.close()
        super().close()

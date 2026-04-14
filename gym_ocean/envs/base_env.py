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

from ..config import Config, EnvironsConfig
from ..vehicles import create_vehicle, get_vehicle_info
from .components import (
    AutoThrustController,
    ConstraintEvaluator,
    EnergyMonitor,
    TerminationTracker,
    ThrustControlMode,
)
from .components.safety import CollisionDetector
from .components.obstacles import ObstacleGenerator
from .components.observation import (
    ObsBounds,
    DEFAULT_RANGES,
    build_vehicle_state,
    build_current_velocity,
    build_energy_state,
)
from ..environment.environs_generator import EnvironsGenerator


class BaseAUVEnv(gym.Env, ABC):
    """AUV 环境基类，处理通用仿真与回合流程。"""

    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 10,
    }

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

        if env_config.task_config is not None:
            self._task_config = env_config.task_config
        else:
            from ..config import resolve_task_config
            self._task_config = resolve_task_config(self.task_name, {})

        # 通用组件
        self._initialize_vehicle()
        self._initialize_episode_state()
        self._initialize_safety()
        self._initialize_runtime_monitors()
        self._initialize_thrust_controller()
        self.obstacle_generator = ObstacleGenerator()
        self._environs_generator = EnvironsGenerator()

        self._setup_spaces()

        # 世界状态（由 reset 填充）
        self._environs = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0
        self.bounds = None
        self._task_info: Dict[str, Any] = {}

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

    def _initialize_episode_state(self) -> None:
        """初始化 episode 计数器与仿真限制参数。"""
        self._max_steps = self._env_config.max_steps
        self._min_reward = self._env_config.min_reward
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None

    def _initialize_safety(self) -> None:
        """初始化碰撞检测、终止追踪与姿态安全限制。"""
        self.collision_detector = CollisionDetector(
            vehicle_radius=self.vehicle.config.safety_radius
        )
        self.termination_tracker = TerminationTracker(verbose=False)
        self._max_roll = getattr(self._task_config, 'max_roll', 1.05)
        self._max_pitch = getattr(self._task_config, 'max_pitch', 1.22)


    def _initialize_runtime_monitors(self) -> None:
        """初始化运行期监控与约束评估组件。

        具体 observation 传感器（如 FLS / DVL / USBL）仍由各子环境自行创建。
        """
        cfg = self._env_config

        if cfg.energy_enabled:
            self.energy_monitor = EnergyMonitor(cfg)
        else:
            self.energy_monitor = None

        self.constraint_evaluator = ConstraintEvaluator(cfg)

    def _initialize_thrust_controller(self) -> None:
        """在自动推力模式下创建前馈+PI 推力控制器。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            cfg = self._env_config
            spec = self.vehicle.action_spec
            cruise_speed = self._task_config.cruise_speed
            thrust_config = {
                'cruise_speed': cruise_speed,
                'Kp': cfg.auto_thrust.get('Kp', 2.0),
                'Ki': cfg.auto_thrust.get('Ki', 1.5),
                'step_size': cfg.step_size,
            }
            self.thrust_controller = AutoThrustController(
                thrust_config,
                auto_channels=spec['auto_channels'],
                full_dim=spec['dim'],
            )
        else:
            self.thrust_controller = None

    def _setup_spaces(self) -> None:
        """基于 vehicle.action_spec 动态配置动作空间。

        AUTO 模式下去除 auto_channels 所标记的通道（由控制器自动管理），
        MANUAL 模式下使用完整动作空间。
        观测空间由子类在 __init__ 中定义。
        """
        spec = self.vehicle.action_spec
        if self.thrust_mode == ThrustControlMode.AUTO:
            auto_idx = set(spec['auto_channels'])
            agent_idx = [i for i in range(spec['dim']) if i not in auto_idx]
            self.action_space = gym.spaces.Box(
                low=spec['low'][agent_idx].astype(np.float32),
                high=spec['high'][agent_idx].astype(np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = gym.spaces.Box(
                low=spec['low'].astype(np.float32),
                high=spec['high'].astype(np.float32),
                dtype=np.float32,
            )

        self.observation_space = None

    # ---------- 核心流程 ----------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境：
        1) 设定随机种子，生成世界（地形、海流、边界）
        2) 调用任务特定初始化，生成任务场景
        3) 初始化载具出生状态，并基于任务上下文统一生成障碍物
        4) 重置传感器/观测，返回首帧观测与元信息
        """
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed % (2**31))

        self._environs = self._environs_generator.generate(self._environs_config)
        # 动态障碍物由任务层(Task)管理，这里初始化为空
        self.obstacles = []
        self.current = self._environs.current
        self.terrain = self._environs.terrain
        self.bounds = self._environs.bounds

        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self.current_time = 0.0
        
        # 重置终止追踪器（重要：必须在每个episode开始时重置）
        self.termination_tracker.reset()

        if self.thrust_controller is not None:
            self.thrust_controller.reset()

        # 先执行任务特定初始化（设置目标位置、生成路径/轨迹等）
        task_info = self._task_reset()
        self._task_info = dict(task_info)

        # 然后初始化 vehicle 状态（可以使用任务特定信息）
        initial_state = self._initialize_vehicle_state()
        self.vehicle.reset(initial_state)

        # 在任务场景和出生点都确定后，统一生成障碍物
        self._generate_obstacles(spawn_position=initial_state[:3])

        if self.energy_monitor:
            self.energy_monitor.reset()

        # 子类钩子：在传感器就绪、观测构建前执行（如更新 path_follower）
        self._on_reset_complete()

        # 延迟初始化渲染器（在 bounds 计算完成后）
        if self._render_mode_pending is not None and self.renderer is None:
            self._initialize_renderer()

        if self.renderer is not None:
            self.renderer.reset()

        info = self._build_info()
        return self._get_observation(), info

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
            nan_state = self.vehicle.state.copy()
            self.vehicle.reset(np.zeros(12))
            self.termination_tracker.check_numerical_stability(nan_state)

        collision_info = self.collision_detector.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain
        )

        base_state = self._build_base_state(collision_info)
        progress, task_step_info = self._task_step(base_state)

        if self.energy_monitor is not None:
            path_length = self._get_task_reference_length()
            self.energy_monitor.update(self.vehicle, progress, path_length)

        task_state = self._build_task_state(base_state, progress, task_step_info)
        state_dict = base_state
        state_dict.update(task_state)

        reward, reward_info = self._compute_reward(state_dict, action_for_reward)

        cost_total, raw_cost_info = self._compute_cost(state_dict, action_for_reward)
        cost_terms = self._standardize_cost_terms(cost_total, raw_cost_info)
        observation = self._get_observation()

        self._step_count += 1
        self._cumulative_reward += reward
        self._last_action = full_action.copy()

        self.termination_tracker.set_step_count(self._step_count)
        terminated = self._is_terminated(state_dict)
        truncated = self._is_truncated(state_dict)

        task_metrics = {'progress': progress, 'time_progress': self.current_time}
        task_metrics.update(task_state)
        task_metrics.update(task_step_info)

        info = self._build_info(
            terminated=terminated,
            truncated=truncated,
            collision_info=collision_info,
            reward_terms=reward_info,
            cost_terms=cost_terms,
            task_metrics=task_metrics,
        )

        return observation, reward, terminated, truncated, info

    # ---------- info 构造 ----------
    def _build_info(
        self,
        *,
        terminated: bool = False,
        truncated: bool = False,
        collision_info: Optional[Dict[str, Any]] = None,
        reward_terms: Optional[Dict[str, Any]] = None,
        cost_terms: Optional[Dict[str, Any]] = None,
        task_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """统一构建 step/reset info 字典。

        内部调用所有子构建器（termination / episode / safety），调用方只需
        传入仿真计算的原始结果。

        'episode_summary' 始终存在；'episode' 键仅在 terminated/truncated 时
        设置，避免与 SB3 Monitor 的 info['episode'] 冲突。
        """
        if cost_terms is None:
            cost_terms = {
                'components': {}, 'total': 0.0, 'any_violation': False,
                'violation_count': 0, 'values': {}, 'thresholds': {}, 'violations': {},
            }

        termination_info = self._build_termination_info(terminated, truncated)
        done = terminated or truncated
        episode_info = self._build_episode_info(terminated, truncated, termination_info)
        safety_metrics = self._build_safety_metrics(collision_info, cost_terms)

        info: Dict[str, Any] = {
            'task_name': self.task_name,
            'task': self._task_info.copy(),
            'bounds': self.bounds.to_dict() if self.bounds else None,
            'episode_summary': episode_info,
            'termination': termination_info,
            'reward_terms': reward_terms if reward_terms is not None else {},
            'cost_terms': cost_terms,
            'task_metrics': task_metrics if task_metrics is not None else {},
            'safety_metrics': safety_metrics,
        }
        if done:
            info['episode'] = info['episode_summary']
        if self.thrust_mode == ThrustControlMode.AUTO and self.thrust_controller is not None:
            info['thrust_controller'] = self.thrust_controller.get_info()
        return info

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
            self.current.simulate_step()
            return self.current(self.vehicle.state)
        return np.zeros(6)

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
            'yaw_rate': self.vehicle.angular_velocity[2],
            'dt': dt,
        }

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

    def _check_base_truncation(
        self,
        state_dict: Dict[str, Any] = None,
        *,
        skip_collision: bool = False,
        max_roll: Optional[float] = None,
        max_pitch: Optional[float] = None,
    ) -> bool:
        """基础截断条件：碰撞、步数超限、累积奖励过低、姿态超限。

        Args:
            state_dict: 状态字典，包含碰撞检测结果。
            skip_collision: 为 True 时跳过碰撞检查（子类自行管理碰撞逻辑时使用）。
            max_roll: 覆盖默认最大滚转角阈值（弧度）。
            max_pitch: 覆盖默认最大俯仰角阈值（弧度）。
        """
        tracker = self.termination_tracker

        if tracker.is_truncated:
            return True

        if not skip_collision and state_dict is not None:
            if tracker.check_collision(state_dict):
                return True

        if self._step_count >= self._max_steps:
            tracker.check_step_limit(self._step_count, self._max_steps)
            return True

        if self._cumulative_reward < self._min_reward:
            tracker.check_reward_threshold(self._cumulative_reward, self._min_reward)
            return True

        roll_limit = max_roll if max_roll is not None else self._max_roll
        pitch_limit = max_pitch if max_pitch is not None else self._max_pitch
        roll = abs(self.vehicle.roll)
        pitch = abs(self.vehicle.pitch)
        if roll > roll_limit or pitch > pitch_limit:
            tracker.check_attitude(roll, pitch, roll_limit, pitch_limit)
            return True

        return False


    @abstractmethod
    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 vehicle 状态，由子类实现。
        
        返回 12 维状态向量：
        - [0:3] 位置 (x, y, z)
        - [3:6] 姿态 (roll, pitch, yaw)
        - [6:9] 线速度 (u, v, w)
        - [9:12] 角速度 (p, q, r)
        """

    def _generate_obstacles(self, spawn_position: Optional[np.ndarray] = None) -> None:
        """在任务场景和出生点确定后统一生成障碍物。"""
        self.obstacles = []
        obs_cfg = self._task_config.obstacles
        has_custom_obstacles = bool(getattr(obs_cfg, 'custom_obstacles', None))
        has_obstacle_count = obs_cfg.count is not None and obs_cfg.count > 0
        has_obstacle_preset = obs_cfg.preset != 'none'

        if not (has_custom_obstacles or has_obstacle_count or has_obstacle_preset):
            return

        obstacle_context = self._get_obstacle_generation_context()
        reference_points = obstacle_context.get('reference_points')
        if reference_points is not None:
            reference_points = np.asarray(reference_points)
            if reference_points.size == 0:
                reference_points = None

        self.obstacles = self.obstacle_generator.generate(
            obs_cfg,
            bounds=self.bounds,
            terrain=self.terrain,
            spawn_position=spawn_position,
            reference_path=obstacle_context.get('reference_path'),
            reference_points=reference_points,
        )

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        """返回障碍物生成所需的任务场景上下文。子类可覆盖。"""
        return {}

    def _get_task_reference_length(self) -> float:
        """返回任务参考长度，用于能耗统计。子类可覆盖。"""
        return 0.0

    def _on_reset_complete(self) -> None:
        """reset 钩子：vehicle/sensors 就绪后、观测构建前调用。子类可覆盖。"""
        pass

    @abstractmethod
    def _task_reset(self) -> Dict[str, Any]:
        """任务特定的 reset 逻辑，返回任务信息。"""

    @abstractmethod
    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """任务特定的 step 逻辑，返回 (progress, info)。"""

    @abstractmethod
    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务相关的状态字段供奖励和任务判定使用。"""

    # ---------- 观测构建辅助 ----------

    def _obs_vehicle(self) -> np.ndarray:
        """载具状态观测（9D）：线速度 + 姿态角 + 角速度，原始物理值。"""
        return build_vehicle_state(self.vehicle)

    def _obs_current(self) -> Optional[np.ndarray]:
        """洋流速度观测（NED 世界系 3D, m/s），未启用时返回 None。"""
        if not self._env_config.observe_current:
            return None
        if self.current is not None:
            return build_current_velocity(
                self.current.get_velocity(self.vehicle.position),
            )
        return np.zeros(3, dtype=np.float32)

    def _obs_fls(self) -> Optional[np.ndarray]:
        """FLS 前视声纳观测（原始距离 m），未配置时返回 None。"""
        if not hasattr(self, 'fls') or self.fls is None:
            return None
        if hasattr(self, '_sonar_ranges') and self._sonar_ranges is not None:
            return self.fls.to_observation(self._sonar_ranges)
        return np.full(self.fls.n_beams, self.fls.config.max_range, dtype=np.float32)

    def _obs_dvl(self) -> Optional[np.ndarray]:
        """DVL 底跟踪观测（原始物理值），未配置时返回 None。"""
        if not hasattr(self, 'dvl') or self.dvl is None:
            return None
        return self.dvl.to_observation(self.vehicle, self.terrain)

    def _obs_energy(self) -> Optional[np.ndarray]:
        """能量状态观测（3D，原始物理值），未启用时返回 None。"""
        if not (self._env_config.observe_energy and self._env_config.energy_enabled):
            return None
        return build_energy_state(self.energy_monitor)

    def _obs_bounds_vehicle(self) -> ObsBounds:
        return DEFAULT_RANGES.vehicle_state_bounds

    def _obs_bounds_current(self) -> Optional[ObsBounds]:
        if not self._env_config.observe_current:
            return None
        return DEFAULT_RANGES.current_velocity_bounds

    def _obs_bounds_fls(self) -> Optional[ObsBounds]:
        if not hasattr(self, 'fls') or self.fls is None:
            return None
        return self.fls.observation_bounds

    def _obs_bounds_dvl(self) -> Optional[ObsBounds]:
        if not hasattr(self, 'dvl') or self.dvl is None:
            return None
        return self.dvl.observation_bounds

    def _obs_bounds_energy(self) -> Optional[ObsBounds]:
        if not (self._env_config.observe_energy and self._env_config.energy_enabled):
            return None
        return DEFAULT_RANGES.energy_state_bounds

    def _common_obs_dim(self) -> int:
        """根据 observe_components 计算通用观测维度。"""
        dim = 0
        for name in self._task_config.observe_components:
            if name == 'vehicle':
                dim += 9
            elif name == 'current':
                if self._env_config.observe_current:
                    dim += 3
            elif name == 'fls':
                if hasattr(self, 'fls') and self.fls is not None:
                    dim += self.fls.n_beams
            elif name == 'dvl':
                if hasattr(self, 'dvl') and self.dvl is not None:
                    dim += self.dvl.observation_size
            elif name == 'energy':
                if self._env_config.observe_energy and self._env_config.energy_enabled:
                    dim += 3
        return dim

    def _common_obs_bounds(self) -> ObsBounds:
        """根据 observe_components 拼接通用观测的物理范围。"""
        _bounds_dispatch = {
            'vehicle': self._obs_bounds_vehicle,
            'current': self._obs_bounds_current,
            'fls': self._obs_bounds_fls,
            'dvl': self._obs_bounds_dvl,
            'energy': self._obs_bounds_energy,
        }
        lows, highs = [], []
        for name in self._task_config.observe_components:
            fn = _bounds_dispatch.get(name)
            if fn is not None:
                b = fn()
                if b is not None:
                    lows.append(b.low)
                    highs.append(b.high)
        if not lows:
            return ObsBounds(
                low=np.array([], dtype=np.float32),
                high=np.array([], dtype=np.float32),
            )
        return ObsBounds(
            low=np.concatenate(lows),
            high=np.concatenate(highs),
        )

    def _build_obs_space(self, common_bounds: ObsBounds, task_bounds: ObsBounds) -> gym.spaces.Box:
        """将通用观测 bounds 和任务 bounds 拼接为 observation_space。"""
        low = np.concatenate([common_bounds.low, task_bounds.low]).astype(np.float32)
        high = np.concatenate([common_bounds.high, task_bounds.high]).astype(np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _build_common_observation(self) -> list:
        """根据 observe_components 构建通用观测片段列表。"""
        _obs_dispatch = {
            'vehicle': self._obs_vehicle,
            'current': self._obs_current,
            'fls': self._obs_fls,
            'dvl': self._obs_dvl,
            'energy': self._obs_energy,
        }
        parts = []
        for name in self._task_config.observe_components:
            fn = _obs_dispatch.get(name)
            if fn is not None:
                result = fn()
                if result is not None:
                    parts.append(result)
        return parts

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

    def _build_episode_info(
        self,
        terminated: bool,
        truncated: bool,
        termination_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建统一的 episode 摘要。

        跨 episode 的累积统计（episode 编号、历史成功率等）
        由训练循环（SB3 Monitor wrapper 等）管理，不在此处维护。
        """
        done = terminated or truncated
        success = bool(termination_info.get('success', False)) if done else False
        return {
            'steps': self._step_count,
            'reward': self._cumulative_reward,
            'done': done,
            'terminated': terminated,
            'truncated': truncated,
            'success': success,
            'termination_reason': termination_info.get('reason', 'not_terminated'),
        }


    def _build_safety_metrics(
        self,
        collision_info: Optional[Dict[str, Any]],
        cost_terms: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建统一的安全指标字典。"""
        collision_info = collision_info or {}
        return {
            'collided': collision_info.get('collided', False),
            'seafloor_collision': collision_info.get('seafloor_collision', False),
            'closest_obstacle_distance': collision_info.get('closest_distance', float('inf')),
            'seafloor_clearance': collision_info.get('seafloor_clearance', float('inf')),
            'total_cost': cost_terms.get('total', 0.0),
            'any_violation': cost_terms.get('any_violation', False),
            'violation_count': cost_terms.get('violation_count', 0),
        }

    def _standardize_cost_terms(
        self,
        total_cost: float,
        cost_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """将环境成本字典标准化为稳定 contract。"""
        meta_keys = {'total', 'any_violation', 'violation_count', 'values', 'thresholds', 'violations'}
        components = {
            name: value for name, value in cost_info.items()
            if name not in meta_keys
        }
        return {
            'components': components,
            'total': float(cost_info.get('total', total_cost)),
            'any_violation': bool(cost_info.get('any_violation', False)),
            'violation_count': int(cost_info.get('violation_count', 0)),
            'values': dict(cost_info.get('values', {})),
            'thresholds': dict(cost_info.get('thresholds', {})),
            'violations': dict(cost_info.get('violations', {})),
        }

    def _build_termination_info(
        self,
        terminated: bool,
        truncated: bool,
    ) -> Dict[str, Any]:
        """从 termination_tracker 获取完整的终止信息。

        reason / reason_category / details 全部由 tracker 负责，
        base_env 仅同步 step() 的 terminated/truncated 标志。
        """
        info = self.termination_tracker.get_termination_info().to_dict()
        info['terminated'] = terminated
        info['truncated'] = truncated
        info['step_count'] = self._step_count
        return info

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

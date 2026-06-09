"""
AUV 环境基类 (BaseAUVEnv)。

提供所有任务环境共享的基础设施：
- Gymnasium 接口（reset / step / render / close）
- 载具动力学积分与海流仿真
- 观测空间构建（配置驱动的组件组合）
- 碰撞检测、姿态安全与终止判定
- 能量监控
- info 字典标准化

子类（任务环境）需实现的抽象方法见 "子类扩展点" 部分。

开发者阅读提示：
- BaseAUVEnv 只处理“任务无关”的仿真外壳；目标、路径、奖励和成功条件由
  具体任务类实现。
- step() 内部形成一个 state_dict。它由 base_state + task_state 合并而来，是奖励、
  终止、info 三处共享的数据契约。新增任务字段时优先放进 _update_task() 的返回值。
- 核心环境保持纯 DRL 接口，不在 info 中产出 Safe-RL cost。约束成本由外部 wrapper
  或安全算法侧按需计算。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..config import Config, EnvironsConfig
from ..vehicles import create_vehicle
from .components import (
    AutoThrustController,
    EnergyMonitor,
    TerminationTracker,
    ThrustControlMode,
)
from .components.safety import CollisionDetector
from .components.obstacles import ObstacleGenerator
from .components.observation import (
    ObsBounds,
    ObsSegment,
    DEFAULT_RANGES,
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
    build_vehicle_state,
    build_current_observation,
    build_fls_observation,
    build_dvl_observation,
    build_energy_state,
)
from ..environment.environs_generator import EnvironsGenerator


class BaseAUVEnv(gym.Env, ABC):
    """AUV 环境基类，管理通用仿真与回合流程。

    生命周期：  __init__  →  reset  →  step × N  →  close

    子类只需关注 "子类扩展点" 部分列出的抽象方法与可覆盖钩子。
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10,
    }

    task_name: str = ""

    # ================================================================
    #  构造与初始化
    # ================================================================

    def __init__(
        self,
        env_config: Optional[Config] = None,
        render_mode: Optional[str] = None,
    ):
        """从 Config 初始化环境全部子系统。

        Args:
            env_config: 环境配置；为 None 时使用默认值。
            render_mode: 'human' | 'rgb_array' | None。
        """
        if env_config is None:
            env_config = Config()

        # Config 是运行期唯一的配置入口。后续子系统只从 env_config / task_config
        # 派生状态，避免同一参数在多个地方被复制后产生漂移。
        self.env_config = env_config

        super().__init__()
        self.render_mode = render_mode
        self.renderer = None
        self._render_mode_pending = render_mode

        self.thrust_mode = env_config.thrust_mode
        if not ThrustControlMode.is_valid(self.thrust_mode):
            raise ValueError(
                f"Invalid thrust_mode: {self.thrust_mode}. "
                f"Must be '{ThrustControlMode.MANUAL}' or '{ThrustControlMode.AUTO}'"
            )

        # env_config.env 描述世界（海流、地形、边界），task_config 描述任务
        # （目标、奖励阈值、传感器开关）。两者拆开可以复用同一任务到不同海况。
        self.environs_config = env_config.env if env_config.env is not None else EnvironsConfig()
        if env_config.task_config is not None:
            self.task_config = env_config.task_config
        else:
            from ..config import resolve_task_config

            self.task_config = resolve_task_config(self.task_name, {})

        # 子系统初始化顺序基本无副作用，但 vehicle 必须先于 safety / thrust controller，
        # 因为后两者需要读取 vehicle 的动作规格和安全半径。
        self._initialize_vehicle()
        self._initialize_episode_state()
        self._initialize_safety()
        self._initialize_runtime_monitors()
        self._initialize_thrust_controller()
        self.obstacle_generator = ObstacleGenerator()
        self._environs_generator = EnvironsGenerator()

        # 世界状态占位（由 reset 填充）。__init__ 不生成地形/海流，是为了让
        # reset(seed=) 对整回合随机性拥有完整控制。
        self._environs = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0
        self.bounds = None
        self.task_info: Dict[str, Any] = {}

        # 传感器占位（由子环境在 _setup_spaces 前覆盖）。BaseAUVEnv 只知道
        # “如何拼接通用传感器观测”，不知道某个任务是否应该启用某个传感器。
        self.fls = None
        self.dvl = None
        self._sonar_ranges = None

        self._setup_spaces()

    def _initialize_vehicle(self) -> None:
        """创建载具实例。"""
        self.vehicle = create_vehicle(
            vehicle_type=self.env_config.vehicle_type,
            config={"step_size": self.env_config.step_size},
        )

    def _initialize_episode_state(self) -> None:
        """初始化回合计数器与限制参数。"""
        self.max_steps = self.env_config.max_steps
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.last_action = None

    def _initialize_safety(self) -> None:
        """初始化碰撞检测器、终止追踪器与姿态阈值。"""
        self.collision_detector = CollisionDetector(
            vehicle_radius=self.vehicle.config.safety_radius,
        )
        self.termination_tracker = TerminationTracker(verbose=False)
        # 姿态阈值从任务配置继承，默认值 1.05 (60°) 和 1.22 (70°)
        self.max_roll = getattr(self.task_config, "max_roll", 1.05)
        self.max_pitch = getattr(self.task_config, "max_pitch", 1.22)

    def _initialize_runtime_monitors(self) -> None:
        """初始化能量监控器。"""
        cfg = self.env_config
        self.energy_monitor = EnergyMonitor(cfg) if cfg.energy_enabled else None

    def _initialize_thrust_controller(self) -> None:
        """在 AUTO 模式下创建前馈 + PI 推力控制器。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            cfg = self.env_config
            spec = self.vehicle.action_spec
            # AUTO 模式把某些推力通道交给控制器，策略只输出剩余通道。
            # augment_action() 会在 step() 里把策略动作补回完整车辆动作。
            self.thrust_controller = AutoThrustController(
                {
                    "cruise_speed": self.task_config.cruise_speed,
                    "Kp": cfg.auto_thrust.get("Kp", 2.0),
                    "Ki": cfg.auto_thrust.get("Ki", 1.5),
                    "step_size": cfg.step_size,
                },
                auto_channels=spec["auto_channels"],
                full_dim=spec["dim"],
            )
        else:
            self.thrust_controller = None

    def _init_fls(self, default_preset: str = "obstacle_avoidance") -> None:
        """根据 task_config 初始化 FLS 传感器。

        Args:
            default_preset: task_config.fls 为空时使用的 FLSConfig 工厂方法名。
        """
        if not self.task_config.enable_fls:
            return
        fls_cfg = self.task_config.fls or {}
        if isinstance(fls_cfg, dict) and fls_cfg:
            self.fls = FLS(FLSConfig.from_dict(fls_cfg))
        else:
            self.fls = FLS(getattr(FLSConfig, default_preset)())

    def _init_dvl(self) -> None:
        """根据 task_config 初始化 DVL 传感器。"""
        if not self.task_config.enable_dvl:
            return
        dvl_cfg = self.task_config.dvl or {}
        self.dvl = DVL(DVLConfig.from_dict(dvl_cfg))

    def _setup_spaces(self) -> None:
        """配置动作空间。

        AUTO 模式去除自动通道，MANUAL 模式保留全部。
        observation_space 由子类在 __init__ 中通过 _build_obs_space 设置。
        """
        spec = self.vehicle.action_spec
        if self.thrust_mode == ThrustControlMode.AUTO:
            # action_spec 使用车辆完整动作维度；这里只暴露 agent 真正可控的维度。
            # 这样训练侧不需要知道哪些通道由低层控制器接管。
            auto_idx = set(spec["auto_channels"])
            agent_idx = [i for i in range(spec["dim"]) if i not in auto_idx]
            self.action_space = gym.spaces.Box(
                low=spec["low"][agent_idx].astype(np.float32),
                high=spec["high"][agent_idx].astype(np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = gym.spaces.Box(
                low=spec["low"].astype(np.float32),
                high=spec["high"].astype(np.float32),
                dtype=np.float32,
            )
        self.observation_space = None

    # ================================================================
    #  Gymnasium 接口
    # ================================================================

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境并返回首帧观测。

        遵循 Gymnasium 规范：显式 reset(seed=) 重新播种 self.np_random，否则沿用
        并推进当前随机流。全部随机性都来自 self.np_random，给定 seed 即可复现整回合。

        流程：种子 → 世界生成 → 任务初始化 → 载具出生 → 障碍物 → 传感器就绪。
        """
        super().reset(seed=seed)

        # 世界生成：地形与洋流都直接共享主随机流 self.np_random。
        # 这样 reset(seed=x) 能复现“地形、海流、任务随机量、传感器噪声”的组合。
        self._environs = self._environs_generator.generate(
            self.environs_config,
            terrain_rng=self.np_random,
            current_rng=self.np_random,
        )
        self.obstacles = []
        self.current = self._environs.current
        self.terrain = self._environs.terrain
        self.bounds = self._environs.bounds

        # 回合状态重置
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.last_action = None
        self.current_time = 0.0
        self.termination_tracker.reset()
        if self.thrust_controller is not None:
            self.thrust_controller.reset()

        # 任务 → 载具 → 障碍物（顺序依赖）：
        # 1. _task_reset() 先生成路径/目标/站点等任务参考；
        # 2. _initialize_vehicle_state() 可以基于任务参考选择出生点；
        # 3. _generate_obstacles() 再避开出生点并贴合路径/目标上下文布障。
        task_info = self._task_reset()
        self.task_info = dict(task_info)
        initial_state = self._initialize_vehicle_state()
        self.vehicle.reset(initial_state)
        self._generate_obstacles(spawn_position=initial_state[:3])

        if self.energy_monitor:
            self.energy_monitor.reset()

        self._on_reset_complete()

        # 渲染器延迟初始化（需要 bounds）。PyVista 场景需要世界边界，不能在
        # __init__ 里提前创建。
        if self._render_mode_pending is not None and self.renderer is None:
            self._initialize_renderer()
        if self.renderer is not None:
            self.renderer.reset()

        return self._get_observation(), self._build_info()

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """执行单步仿真。

        流程：动作处理 → 动力学积分 → 碰撞检测 → 任务逻辑 →
              奖励 → 终止判定 → 返回 (obs, reward, terminated, truncated, info)。
        """
        full_action = self._to_full_action(action)

        # 物理仿真先于任务更新：任务误差、奖励和终止都基于积分后的新状态。
        current_velocity = self._simulate_current()
        self._update_moving_obstacles(current_velocity)
        dt = self.env_config.step_size
        self.vehicle.step(full_action, dt, current_velocity)
        self.current_time += dt

        # 数值稳定性检查。出现 NaN/Inf 时立刻把车辆清零，避免后续渲染、传感器、
        # reward 继续传播非有限值；TerminationTracker 记录真实失败原因。
        if not np.isfinite(self.vehicle.state).all():
            nan_state = self.vehicle.state.copy()
            self.vehicle.reset(np.zeros(12))
            self.termination_tracker.check_numerical_stability(nan_state)

        # 碰撞 → 任务 → 能量。collision_info 是 base_state 的一部分；
        # 任务可在 _update_task() 中读取碰撞/间隙信息来更新任务状态。
        collision_info = self.collision_detector.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain,
        )
        base_state = self._build_base_state(collision_info)
        task_state = self._update_task(base_state)
        progress = task_state.get("progress", 0.0)
        state_dict = {**base_state, **task_state}

        if self.energy_monitor is not None:
            # reference_length 由任务 reset 写进 task_info。路径/轨迹任务通常填真实长度，
            # 点目标/悬停任务可以留 0，让能效统计只记录能耗不计算单位进度效率。
            self.energy_monitor.update(
                self.vehicle,
                progress,
                self.task_info.get("reference_length", 0.0),
            )

        # 奖励使用 agent 原始动作，而不是 full_action。AUTO 模式下这样可以避免
        # PI 控制器补上的通道被错误计入策略动作惩罚。
        reward, reward_info = self._compute_reward(state_dict, action)
        observation = self._get_observation()

        # 更新计数
        self.step_count += 1
        self.cumulative_reward += reward
        self.last_action = full_action.copy()

        # 终止判定分为 Gymnasium 的 terminated（成功/任务自然结束）和 truncated
        # （碰撞、超时、姿态越界等失败或外部限制）。
        self.termination_tracker.set_step_count(self.step_count)
        terminated = self._is_terminated(state_dict)
        truncated = self._is_truncated(state_dict)

        # info 是训练/evaluate/日志统一消费的外部合同。task_metrics 保留本步任务
        # 状态快照，reward_terms 保留奖励分解，termination 保留结束原因。
        task_metrics = {"time_progress": self.current_time, **task_state}

        info = self._build_info(
            terminated=terminated,
            truncated=truncated,
            collision_info=collision_info,
            reward_terms=reward_info,
            task_metrics=task_metrics,
        )
        return observation, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """渲染当前帧；无渲染器时返回 None。"""
        if self.renderer is None:
            return None
        self.renderer.update(self, self.last_action)
        return self.renderer.render(self)

    def close(self) -> None:
        """释放渲染器等外部资源。"""
        if hasattr(self, "renderer") and self.renderer is not None:
            self.renderer.close()
        super().close()

    # ================================================================
    #  观测系统
    # ================================================================

    def _is_component_enabled(self, component: str) -> bool:
        """判断指定观测组件是否启用（配置开关 + 运行时可用性）。"""
        # vehicle 是所有任务的最小可观测状态；其它组件同时受配置和运行时实例约束。
        if component == "vehicle":
            return True
        if component == "current":
            return self.env_config.observe_current
        if component == "fls":
            return self.task_config.enable_fls and self.fls is not None
        if component == "dvl":
            return self.task_config.enable_dvl and self.dvl is not None
        if component == "energy":
            return self.env_config.energy_enabled and self.energy_monitor is not None
        return False

    def _build_component_observation(self, component: str) -> np.ndarray:
        """构建单个组件的观测向量，具体逻辑委托给 observation_utils。"""
        if component == "vehicle":
            return build_vehicle_state(self.vehicle)
        elif component == "current":
            return build_current_observation(self.current, self.vehicle.position)
        elif component == "fls":
            return build_fls_observation(self.fls, self._sonar_ranges)
        elif component == "dvl":
            return build_dvl_observation(self.dvl, self.vehicle, self.terrain, self.np_random)
        elif component == "energy":
            return build_energy_state(self.energy_monitor)
        raise ValueError(f"未知观测组件: {component}")

    def _enabled_components(self) -> list[str]:
        """返回当前已启用的观测组件名列表。"""
        return [c for c in self.task_config.observe_components if self._is_component_enabled(c)]

    def _component_bounds(self, component: str) -> ObsBounds:
        """返回指定通用观测组件的物理范围。"""
        if component == "vehicle":
            return DEFAULT_RANGES.vehicle_state_bounds
        if component == "current":
            return DEFAULT_RANGES.current_velocity_bounds
        if component == "fls" and self.fls is not None:
            return self.fls.observation_bounds
        if component == "dvl" and self.dvl is not None:
            return self.dvl.observation_bounds
        if component == "energy":
            return DEFAULT_RANGES.energy_state_bounds
        raise ValueError(f"无法构建观测组件 bounds: {component}")

    def _observation_segments(self) -> list[ObsSegment]:
        """返回当前启用的通用观测段，统一承载布局和运行时取值。"""
        # 用 ObsSegment 绑定 name/bounds/build，确保 observation_space 的段顺序
        # 与 _get_observation() 的运行时拼接顺序完全一致。
        return [
            ObsSegment(
                name=component,
                bounds=self._component_bounds(component),
                build=lambda component=component: self._build_component_observation(component),
            )
            for component in self._enabled_components()
        ]

    def _build_common_observation(self) -> list:
        """按 observe_components 配置拼装通用观测片段。"""
        return [segment.build() for segment in self._observation_segments()]

    def _common_obs_bounds(self) -> ObsBounds:
        """按 observe_components 配置拼接通用观测物理范围。"""
        segments = self._observation_segments()
        if not segments:
            return ObsBounds(
                low=np.array([], dtype=np.float32), high=np.array([], dtype=np.float32)
            )
        low_parts = [segment.bounds.low for segment in segments]
        high_parts = [segment.bounds.high for segment in segments]
        return ObsBounds(low=np.concatenate(low_parts), high=np.concatenate(high_parts))

    def _build_obs_space(self, task_bounds: ObsBounds) -> gym.spaces.Box:
        """拼接 common + task bounds 构造 observation_space。

        子类在 __init__ 中调用：
            self.observation_space = self._build_obs_space(task_bounds)
        """
        common = self._common_obs_bounds()
        low = np.concatenate([common.low, task_bounds.low]).astype(np.float32)
        high = np.concatenate([common.high, task_bounds.high]).astype(np.float32)
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _get_observation(self) -> np.ndarray:
        """拼接 common + task 观测向量。"""
        parts = self._build_common_observation()
        parts.extend(self._build_task_observation())
        return np.concatenate(parts).astype(np.float32)

    # ================================================================
    #  状态与 info 构建
    # ================================================================

    def _build_base_state(self, collision_info: dict) -> Dict[str, Any]:
        """构建任务无关的基础状态字典（位姿、速度、碰撞、能耗等）。"""
        dt = self.env_config.step_size
        # base_state 字段必须保持任务无关：任何 env 都可以安全读取这些键。
        # 任务特定字段（如 cross_track_error、goal_distance）由 _update_task() 追加。
        state_dict: Dict[str, Any] = {
            "position": self.vehicle.position,
            "velocity": self.vehicle.velocity,
            "attitude": self.vehicle.attitude,
            "collided": collision_info.get("collided", False),
            "closest_obstacle_distance": collision_info.get("closest_distance", float("inf")),
            "min_obstacle_clearance": collision_info.get("min_obstacle_clearance", float("inf")),
            "seafloor_collision": collision_info.get("seafloor_collision", False),
            "seafloor_clearance": collision_info.get("seafloor_clearance", float("inf")),
            "time_progress": self.current_time,
            "roll": self.vehicle.roll,
            "roll_rate": self.vehicle.angular_velocity[0],
            "yaw_rate": self.vehicle.angular_velocity[2],
            "dt": dt,
        }

        if self.energy_monitor is not None:
            # energy_monitor.update() 在本步后半段执行，因此这里读取的是“上一时刻”
            # 累计能耗；reward 若需要本步功率，可读取 vehicle.power_consumption。
            power = self.energy_monitor.get_current_power()
            state_dict["power"] = power
            state_dict["energy_step"] = power * dt
            state_dict["energy_efficiency"] = self.energy_monitor.get_energy_efficiency()
        else:
            power = getattr(self.vehicle, "power_consumption", 0.0)
            state_dict["power"] = power
            state_dict["energy_step"] = power * dt

        return state_dict

    def _build_info(
        self,
        *,
        terminated: bool = False,
        truncated: bool = False,
        collision_info: Optional[Dict[str, Any]] = None,
        reward_terms: Optional[Dict[str, Any]] = None,
        task_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """构建标准化 info 字典（供 reset / step 使用）。

        键结构：
            task_name, task, bounds, episode_summary,
            termination, reward_terms,
            collision, task_metrics, [episode], [thrust_controller]

        注：核心环境是纯净 DRL 环境，不产出 cost/约束信息；需要 Safe-RL
        约束的研究在外部 wrapper 中计算并注入。
        """
        termination_info = self.termination_tracker.get_termination_info().to_dict()
        termination_info["terminated"] = terminated
        termination_info["truncated"] = truncated
        termination_info["step_count"] = self.step_count

        done = terminated or truncated
        episode_info = {
            "steps": self.step_count,
            "reward": self.cumulative_reward,
            # success 只在回合结束时有意义；非 done 步固定 False，避免训练侧把中间
            # info 误当作已成功 episode。
            "success": (bool(termination_info.get("success", False)) if done else False),
        }

        info: Dict[str, Any] = {
            "task_name": self.task_name,
            "task": self.task_info.copy(),
            "bounds": self.bounds.to_dict() if self.bounds else None,
            "episode_summary": episode_info,
            "termination": termination_info,
            "reward_terms": reward_terms or {},
            "collision": collision_info or {},
            "task_metrics": task_metrics or {},
        }
        if done:
            info["episode"] = info["episode_summary"]
        if self.thrust_mode == ThrustControlMode.AUTO and self.thrust_controller is not None:
            info["thrust_controller"] = self.thrust_controller.get_info()
        return info

    # ================================================================
    #  安全（截断守卫）
    # ================================================================

    def _check_base_truncation(
        self,
        state_dict: Dict[str, Any] = None,
        *,
        skip_collision: bool = False,
        max_roll: Optional[float] = None,
        max_pitch: Optional[float] = None,
    ) -> bool:
        """通用截断检测：碰撞、步数、姿态超限。

        条件判断与原因记录统一由 TerminationTracker 完成，此方法仅编排调用顺序。

        Args:
            state_dict: 当步状态字典（含碰撞信息）。
            skip_collision: 跳过碰撞判定（子类自行处理时设 True）。
            max_roll: 覆盖默认最大滚转角（rad）。
            max_pitch: 覆盖默认最大俯仰角（rad）。
        """
        tracker = self.termination_tracker
        if tracker.is_truncated:
            return True
        if not skip_collision and state_dict is not None:
            if tracker.check_collision(state_dict):
                return True
        if tracker.check_step_limit(self.step_count, self.max_steps):
            return True
        return tracker.check_attitude(
            abs(self.vehicle.roll),
            abs(self.vehicle.pitch),
            max_roll if max_roll is not None else self.max_roll,
            max_pitch if max_pitch is not None else self.max_pitch,
        )

    # ================================================================
    #  内部子流程
    # ================================================================

    def _to_full_action(self, action: np.ndarray) -> np.ndarray:
        """将智能体动作转为载具全动作并做边界校验。

        AUTO 模式下补全被 PI 控制器接管的推力通道；MANUAL 模式直接透传。
        奖励始终使用智能体的原始动作，此返回值只喂给载具积分。
        """
        if self.thrust_mode == ThrustControlMode.AUTO:
            action = self.thrust_controller.augment_action(action, self.vehicle)
        return self.vehicle.validate_action(action)

    def _simulate_current(self) -> np.ndarray:
        """推进海流模型并返回载具位置的 6D 流速。"""
        if self.current is not None:
            self.current.simulate_step()
            return self.current(self.vehicle.state)
        return np.zeros(6)

    def _update_moving_obstacles(
        self,
        current_velocity: Optional[np.ndarray] = None,
    ) -> None:
        """驱动移动障碍物位置更新（含洋流耦合）。"""
        dt = self.env_config.step_size
        for obstacle in self.obstacles:
            if not hasattr(obstacle, "update"):
                continue
            if (
                current_velocity is not None
                and hasattr(obstacle, "set_current_velocity")
                and self.current is not None
            ):
                obs_current = self.current(np.concatenate([obstacle.position, np.zeros(9)]))
                obstacle.set_current_velocity(obs_current[:3])
            obstacle.update(dt)

    def _generate_obstacles(
        self,
        spawn_position: Optional[np.ndarray] = None,
    ) -> None:
        """在任务场景与出生点确定后统一生成障碍物。"""
        self.obstacles = []
        obstacle_config = self.task_config.obstacles
        has_any = (
            bool(getattr(obstacle_config, "custom_obstacles", None))
            or (obstacle_config.count is not None and obstacle_config.count > 0)
            or obstacle_config.preset != "none"
        )
        if not has_any:
            return

        reference = self._get_obstacle_generation_context()
        reference_points = reference.get("reference_points")
        # reference_points 允许任务把路径点/航点传给障碍物生成器，用于“沿路径布障”
        # 或“避开目标附近”。空数组视为未提供，避免生成器误判。
        if reference_points is not None:
            reference_points = np.asarray(reference_points)
            if reference_points.size == 0:
                reference_points = None

        self.obstacles = self.obstacle_generator.generate(
            obstacle_config,
            bounds=self.bounds,
            terrain=self.terrain,
            spawn_position=spawn_position,
            reference_path=reference.get("reference_path"),
            reference_points=reference_points,
            rng=self.np_random,
        )

    def _initialize_renderer(self) -> None:
        """延迟初始化 PyVista 渲染器（需要 bounds 已就绪）。"""
        mode = self._render_mode_pending
        if mode in ("pyvista", "pyvista_human", "pyvista_rgb", "human", "rgb_array"):
            from ..visualization.renderers import PyVistaRenderer

            self.renderer = PyVistaRenderer(
                render_mode=("human" if mode not in ("pyvista_rgb", "rgb_array") else "rgb_array"),
                off_screen=(mode in ("pyvista_rgb", "rgb_array")),
                bounds=self.bounds,
            )

    # ================================================================
    #  子类扩展点（抽象方法 & 可覆盖钩子）
    # ================================================================

    @abstractmethod
    def _task_reset(self) -> Dict[str, Any]:
        """任务特定 reset：生成目标/路径/轨迹等，返回 task_info 字典。"""

    @abstractmethod
    def _initialize_vehicle_state(self) -> np.ndarray:
        """返回 12D 初始状态 [pos(3), att(3), vel(3), ang_vel(3)]。"""

    @abstractmethod
    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """推进任务逻辑并返回任务状态字段（并入 state_dict 供奖励/终止使用）。

        返回字典必须包含 "progress"（float，任务进度，用于能耗统计与 info）；
        其余任务字段（跟踪误差、目标距离、剩余里程等）按需加入。
        """

    @abstractmethod
    def _build_task_observation(self) -> list:
        """返回任务特定观测片段列表 list[np.ndarray]。"""

    @abstractmethod
    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算奖励，返回 (reward, reward_terms)。"""

    @abstractmethod
    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """判断是否成功终止（任务完成）。"""

    @abstractmethod
    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """判断是否截断（失败 / 超时）。"""

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        """返回障碍物生成的任务上下文（子类可覆盖）。

        常见键：
            reference_path: 连续路径对象，供生成器沿路径采样障碍物。
            reference_points: 离散航点/轨迹采样点，供生成器计算避让区域。

        默认空字典表示任务不提供额外上下文，只按 bounds / terrain / spawn_position
        生成障碍物。
        """
        return {}

    def _on_reset_complete(self) -> None:
        """reset 完成钩子：载具/传感器就绪后、观测构建前调用（子类可覆盖）。"""

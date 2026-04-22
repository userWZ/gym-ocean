"""
AUV 环境基类 (BaseAUVEnv)。

提供所有任务环境共享的基础设施：
- Gymnasium 接口（reset / step / render / close）
- 载具动力学积分与海流仿真
- 观测空间构建（配置驱动的组件组合）
- 碰撞检测、姿态安全与终止判定
- 能量监控与 Safe-RL 约束成本计算
- info 字典标准化

子类（任务环境）需实现的抽象方法见 "子类扩展点" 部分。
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
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
    build_vehicle_state,
    build_current_observation,
    build_fls_observation,
    build_dvl_observation,
    build_energy_state,
    component_bounds,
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

        self.env_config = env_config
        self.thrust_mode = env_config.thrust_mode

        super().__init__()
        self.render_mode = render_mode
        self.renderer = None
        self._render_mode_pending = render_mode

        if not ThrustControlMode.is_valid(self.thrust_mode):
            raise ValueError(
                f"Invalid thrust_mode: {self.thrust_mode}. "
                f"Must be '{ThrustControlMode.MANUAL}' or '{ThrustControlMode.AUTO}'"
            )

        self.environs_config = env_config.env if env_config.env is not None else EnvironsConfig()
        if env_config.task_config is not None:
            self.task_config = env_config.task_config
        else:
            from ..config import resolve_task_config

            self.task_config = resolve_task_config(self.task_name, {})
        self._config_seed = self._resolve_config_seed()
        self._config_seed_consumed = False

        # 子系统初始化
        self._initialize_vehicle()
        self._initialize_episode_state()
        self._initialize_safety()
        self._initialize_runtime_monitors()
        self._initialize_thrust_controller()
        self.obstacle_generator = ObstacleGenerator()
        self._environs_generator = EnvironsGenerator()

        # 世界状态占位（由 reset 填充）
        self._environs = None
        self.obstacles = []
        self.current = None
        self.terrain = None
        self.current_time = 0.0
        self.bounds = None
        self.task_info: Dict[str, Any] = {}
        self._episode_seed: Optional[int] = None

        # 传感器占位（由子环境在 _setup_spaces 前覆盖）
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
        self.min_reward = self.env_config.min_reward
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
        """初始化能量监控器与约束评估器。"""
        cfg = self.env_config
        self.energy_monitor = EnergyMonitor(cfg) if cfg.energy_enabled else None
        self.constraint_evaluator = ConstraintEvaluator(cfg)

    def _initialize_thrust_controller(self) -> None:
        """在 AUTO 模式下创建前馈 + PI 推力控制器。"""
        if self.thrust_mode == ThrustControlMode.AUTO:
            cfg = self.env_config
            spec = self.vehicle.action_spec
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
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境并返回首帧观测。

        流程：种子 → 世界生成 → 任务初始化 → 载具出生 → 障碍物 → 传感器就绪。
        """
        reset_seed = self._resolve_reset_seed(seed)
        self._config_seed_consumed = True
        super().reset(seed=reset_seed)
        self._episode_seed = self._resolve_episode_seed(reset_seed)

        # 世界生成
        terrain_rng = np.random.default_rng(self._get_component_seed("terrain"))
        self._environs = self._environs_generator.generate(
            self.environs_config,
            terrain_rng=terrain_rng,
            current_seed=self._get_component_seed("current"),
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

        # 任务 → 载具 → 障碍物（顺序依赖）
        task_info = self._task_reset()
        self.task_info = dict(task_info)
        initial_state = self._initialize_vehicle_state()
        self.vehicle.reset(initial_state)
        self._generate_obstacles(spawn_position=initial_state[:3])

        if self.energy_monitor:
            self.energy_monitor.reset()

        self._on_reset_complete()

        # 渲染器延迟初始化（需要 bounds）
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
              奖励/成本 → 终止判定 → 返回 (obs, reward, terminated, truncated, info)。
        """
        full_action, action_for_reward = self._prepare_action(action)

        # 物理仿真
        current_velocity = self._simulate_current()
        self._update_moving_obstacles(current_velocity)
        dt = self.env_config.step_size
        self.vehicle.step(full_action, dt, current_velocity)
        self.current_time += dt

        # 数值稳定性检查
        if not np.isfinite(self.vehicle.state).all():
            nan_state = self.vehicle.state.copy()
            self.vehicle.reset(np.zeros(12))
            self.termination_tracker.check_numerical_stability(nan_state)

        # 碰撞 → 任务 → 能量
        collision_info = self.collision_detector.check_collisions(
            self.vehicle.state,
            self.obstacles,
            self.terrain,
        )
        base_state = self._build_base_state(collision_info)
        progress, task_step_info = self._task_step(base_state)

        if self.energy_monitor is not None:
            self.energy_monitor.update(
                self.vehicle,
                progress,
                self._get_task_reference_length(),
            )

        # 合并状态、计算奖励与成本
        task_state = self._build_task_state(base_state, progress, task_step_info)
        state_dict = {**base_state, **task_state}

        reward, reward_info = self._compute_reward(state_dict, action_for_reward)
        _, cost_terms = self._compute_cost(state_dict, action_for_reward)
        observation = self._get_observation()

        # 更新计数
        self.step_count += 1
        self.cumulative_reward += reward
        self.last_action = full_action.copy()

        # 终止判定
        self.termination_tracker.set_step_count(self.step_count)
        terminated = self._is_terminated(state_dict)
        truncated = self._is_truncated(state_dict)

        # 构造 info
        task_metrics = {"progress": progress, "time_progress": self.current_time}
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
        checks = {
            "vehicle": lambda: True,
            "current": lambda: self.env_config.observe_current,
            "fls": lambda: self.task_config.enable_fls and self.fls is not None,
            "dvl": lambda: self.task_config.enable_dvl and self.dvl is not None,
            "energy": lambda: (self.env_config.energy_enabled and self.energy_monitor is not None),
        }
        check = checks.get(component)
        return check() if check is not None else False

    def _build_component_observation(self, component: str) -> np.ndarray:
        """构建单个组件的观测向量，具体逻辑委托给 observation_utils。"""
        if component == "vehicle":
            return build_vehicle_state(self.vehicle)
        elif component == "current":
            return build_current_observation(self.current, self.vehicle.position)
        elif component == "fls":
            return build_fls_observation(self.fls, self._sonar_ranges)
        elif component == "dvl":
            return build_dvl_observation(self.dvl, self.vehicle, self.terrain)
        elif component == "energy":
            return build_energy_state(self.energy_monitor)
        raise ValueError(f"未知观测组件: {component}")

    def _enabled_components(self) -> list[str]:
        """返回当前已启用的观测组件名列表。"""
        return [c for c in self.task_config.observe_components if self._is_component_enabled(c)]

    def _build_common_observation(self) -> list:
        """按 observe_components 配置拼装通用观测片段。"""
        return [self._build_component_observation(c) for c in self._enabled_components()]

    def _common_obs_bounds(self) -> ObsBounds:
        """按 observe_components 配置拼接通用观测物理范围。"""
        enabled = self._enabled_components()
        if not enabled:
            return ObsBounds(
                low=np.array([], dtype=np.float32), high=np.array([], dtype=np.float32)
            )
        bounds_list = [component_bounds(c, fls=self.fls, dvl=self.dvl) for c in enabled]
        low_parts = [b.low for b in bounds_list]
        high_parts = [b.high for b in bounds_list]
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
        cost_terms: Optional[Dict[str, Any]] = None,
        task_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """构建标准化 info 字典（供 reset / step 使用）。

        键结构：
            task_name, task, bounds, episode_summary,
            termination, reward_terms, cost_terms,
            collision, task_metrics, [episode], [thrust_controller]
        """
        if cost_terms is None:
            cost_terms = {
                "components": {},
                "total": 0.0,
                "any_violation": False,
                "violation_count": 0,
                "values": {},
                "thresholds": {},
                "violations": {},
                "normalized_components": {},
                "limits": {},
                "priorities": {},
                "hard_violation": False,
                "soft_violation": False,
            }

        termination_info = self.termination_tracker.get_termination_info().to_dict()
        termination_info["terminated"] = terminated
        termination_info["truncated"] = truncated
        termination_info["step_count"] = self.step_count

        done = terminated or truncated
        episode_info = {
            "steps": self.step_count,
            "reward": self.cumulative_reward,
            "success": (bool(termination_info.get("success", False)) if done else False),
        }

        info: Dict[str, Any] = {
            "task_name": self.task_name,
            "task": self.task_info.copy(),
            "bounds": self.bounds.to_dict() if self.bounds else None,
            "episode_summary": episode_info,
            "termination": termination_info,
            "reward_terms": reward_terms or {},
            "cost_terms": cost_terms,
            "collision": collision_info or {},
            "task_metrics": task_metrics or {},
        }
        if done:
            info["episode"] = info["episode_summary"]
        if self.thrust_mode == ThrustControlMode.AUTO and self.thrust_controller is not None:
            info["thrust_controller"] = self.thrust_controller.get_info()
        return info

    # ================================================================
    #  安全与约束
    # ================================================================

    def _check_base_truncation(
        self,
        state_dict: Dict[str, Any] = None,
        *,
        skip_collision: bool = False,
        max_roll: Optional[float] = None,
        max_pitch: Optional[float] = None,
    ) -> bool:
        """通用截断检测：碰撞、步数、累积奖励、姿态超限。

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
        if tracker.check_reward_threshold(self.cumulative_reward, self.min_reward):
            return True
        return tracker.check_attitude(
            abs(self.vehicle.roll),
            abs(self.vehicle.pitch),
            max_roll if max_roll is not None else self.max_roll,
            max_pitch if max_pitch is not None else self.max_pitch,
        )

    def _compute_cost(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, Any]]:
        """计算 Safe-RL 约束成本。

        使用 constraint_evaluator 评估所有安全约束。
        子类可覆盖以添加任务特定约束。

        Returns:
            (total_cost, cost_terms_dict)
        """
        constraint_info = self.constraint_evaluator.evaluate_all_constraints(
            vessel=self.vehicle,
            action=action,
            min_obstacle_clearance=state_dict.get("min_obstacle_clearance", float("inf")),
            energy_monitor=self.energy_monitor,
            state_dict=state_dict,
        )

        components = dict(constraint_info["costs"])
        normalized_components = dict(constraint_info.get("normalized_costs", {}))
        violations = dict(constraint_info.get("violations", {}))
        values = dict(constraint_info.get("values", {}))
        thresholds = dict(constraint_info.get("thresholds", {}))
        total_cost = constraint_info["total_cost"]
        any_violation = bool(constraint_info["any_violation"])
        hard_violation = bool(constraint_info.get("hard_violation", False))

        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            components["collision_event"] = 1.0
            normalized_components["collision_event"] = 1.0
            violations["collision_event"] = True
            values["collision_event"] = True
            thresholds["collision_event"] = False
            total_cost += 1.0
            any_violation = True
            hard_violation = True
        else:
            components["collision_event"] = 0.0
            normalized_components["collision_event"] = 0.0
            violations["collision_event"] = False
            values["collision_event"] = False
            thresholds["collision_event"] = False

        cost_terms = {
            "components": components,
            "normalized_components": normalized_components,
            "total": float(total_cost),
            "any_violation": any_violation,
            "violation_count": int(sum(bool(v) for v in violations.values())),
            "values": values,
            "thresholds": thresholds,
            "violations": violations,
            "limits": dict(constraint_info.get("limits", {})),
            "priorities": dict(constraint_info.get("priorities", {})),
            "hard_violation": hard_violation,
            "soft_violation": bool(constraint_info.get("soft_violation", False)),
        }
        return total_cost, cost_terms

    # ================================================================
    #  内部子流程
    # ================================================================

    def _prepare_action(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """处理动作：AUTO 模式补全推力通道。

        Returns:
            (full_action, action_for_reward)
        """
        if self.thrust_mode == ThrustControlMode.AUTO:
            full_action = self.thrust_controller.augment_action(action, self.vehicle)
            action_for_reward = action
        else:
            full_action = action
            action_for_reward = action
        return self.vehicle.validate_action(full_action), action_for_reward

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
        obs_cfg = self.task_config.obstacles
        has_any = (
            bool(getattr(obs_cfg, "custom_obstacles", None))
            or (obs_cfg.count is not None and obs_cfg.count > 0)
            or obs_cfg.preset != "none"
        )
        if not has_any:
            return

        ctx = self._get_obstacle_generation_context()
        ref_pts = ctx.get("reference_points")
        if ref_pts is not None:
            ref_pts = np.asarray(ref_pts)
            if ref_pts.size == 0:
                ref_pts = None

        self.obstacles = self.obstacle_generator.generate(
            obs_cfg,
            bounds=self.bounds,
            terrain=self.terrain,
            spawn_position=spawn_position,
            reference_path=ctx.get("reference_path"),
            reference_points=ref_pts,
            rng=self.np_random,
        )

    def _resolve_config_seed(self) -> Optional[int]:
        """解析配置中的主 seed；仅作为环境首次 reset 的默认 seed。"""
        task_seed = getattr(self.task_config, "seed", None)
        if task_seed is not None:
            return int(task_seed)

        env_seed = getattr(self.environs_config, "seed", None)
        if env_seed is not None:
            return int(env_seed)

        return None

    def _resolve_reset_seed(self, seed: Optional[int]) -> Optional[int]:
        """解析 Gymnasium reset(seed) 使用的 seed。

        显式 reset(seed) 优先；配置 seed 只在第一次 reset() 时初始化主 RNG，
        后续无参 reset() 沿用并推进同一条随机流。
        """
        if seed is not None:
            return int(seed)
        if not self._config_seed_consumed:
            return self._config_seed
        return None

    def _resolve_episode_seed(self, reset_seed: Optional[int]) -> int:
        """为本回合派生稳定的组件 seed 根。"""
        if reset_seed is not None:
            return int(reset_seed) % (2**32)
        return int(self.np_random.integers(0, 2**32, dtype=np.uint32))

    def _get_component_seed(self, component_name: str) -> Optional[int]:
        """从回合 seed 派生组件 seed，避免传感器扰动主 RNG 流。"""
        if self._episode_seed is None:
            return None

        salt = 0
        for ch in component_name.encode("utf-8"):
            salt = (salt * 131 + ch) % (2**32)
        return (int(self._episode_seed) + salt) % (2**32)

    def _initialize_renderer(self) -> None:
        """延迟初始化 PyVista 渲染器（需要 bounds 已就绪）。"""
        rm = self._render_mode_pending
        if rm in ("pyvista", "pyvista_human", "pyvista_rgb", "human", "rgb_array"):
            from ..visualization.renderers import PyVistaRenderer

            self.renderer = PyVistaRenderer(
                render_mode=("human" if rm not in ("pyvista_rgb", "rgb_array") else "rgb_array"),
                off_screen=(rm in ("pyvista_rgb", "rgb_array")),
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
    def _task_step(
        self,
        state_dict: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """任务特定 step 逻辑，返回 (progress, task_step_info)。"""

    @abstractmethod
    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务相关状态字段（合并入 state_dict 供奖励/终止使用）。"""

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
        """返回障碍物生成的任务上下文（子类可覆盖）。"""
        return {}

    def _get_task_reference_length(self) -> float:
        """返回任务参考路径长度，用于能耗效率统计（子类可覆盖）。"""
        return 0.0

    def _on_reset_complete(self) -> None:
        """reset 完成钩子：载具/传感器就绪后、观测构建前调用（子类可覆盖）。"""

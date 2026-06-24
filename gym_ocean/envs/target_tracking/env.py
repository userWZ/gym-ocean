"""
动态目标追踪环境。

任务目标：AUV 在复杂海洋环境中追踪一个自主运动目标，
保持期望跟踪距离，并尽量让目标维持在载体前方可观测区域内。

设计原则：
- 不复用 trajectory/path 参考，而是引入独立运动目标
- 观测以 USBL 相对测量为主，可选叠加 FLS 与能量信息
- 任务复杂度控制在 benchmark 友好范围，不引入额外估计器链路

实现要点：
- 目标自身有位置、速度、heading 和 phase，_advance_target() 每步推进它。
- _refresh_tracking_state() 是本环境的核心状态汇总：USBL 测量、相对距离、
  closing_speed、lost_target_steps、tracking_stable_steps 都在这里更新。
- 成功要求连续稳定追踪 hold_duration 步，而不是单步距离达标。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ..components.observation import (
    ObsBounds,
    USBL,
    USBLConfig,
)
from ...utils import Rzyx
from .rewards import TargetTrackingReward


class TargetTrackingEnv(BaseAUVEnv):
    """动态目标追踪任务环境。"""

    task_name = "target_tracking"
    _default_config_yaml = "target_tracking/default"

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config

                env_config = Config.from_yaml(self._default_config_yaml)
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        # 目标追踪的关键阈值：期望距离、容差、最大失联步数、目标碰撞距离。
        self._target_distance = self.task_config.target_distance
        self._distance_tolerance = self.task_config.distance_tolerance
        self._max_distance = self.task_config.max_distance
        self._hold_duration = self.task_config.hold_duration
        self._lost_steps_limit = self.task_config.lost_steps_limit
        self._spawn_radius = self.task_config.spawn_radius
        self._target_depth_range = tuple(self.task_config.target_depth_range)
        self._target_speed = self.task_config.target_speed
        self._max_target_speed = self.task_config.max_target_speed
        self._motion_pattern = self.task_config.motion_pattern
        self._heading_noise_std = self.task_config.heading_noise_std
        self._turn_rate = self.task_config.turn_rate
        self._vertical_rate = self.task_config.vertical_rate
        self._target_collision_distance = self.task_config.target_collision_distance
        self._azimuth_tolerance = np.deg2rad(self.task_config.azimuth_tolerance_deg)
        self._elevation_tolerance = np.deg2rad(self.task_config.elevation_tolerance_deg)

        if self.task_config.enable_usbl:
            # USBL 是目标相对测量的主要来源；没有 USBL 时仍可用真实状态做
            # reward/termination，但 target_detected 会保持 False。
            usbl_cfg = (
                self.env_config.usbl
                if isinstance(self.env_config.usbl, USBLConfig)
                else USBLConfig()
            )
            self.usbl = USBL(usbl_cfg)
        else:
            self.usbl = None

        self._init_fls()
        self._init_dvl()

        reward_configs = self.env_config.reward_configs
        # Reward 分为距离保持、方位对准和可见性三块，直接对应 _refresh_tracking_state
        # 产生的 range/azimuth/elevation/detected 字段。
        self.reward_model = TargetTrackingReward(
            range_cfg=reward_configs.get("range_tracking", {}),
            bearing_cfg=reward_configs.get("bearing_alignment", {}),
            visibility_cfg=reward_configs.get("visibility", {}),
            max_distance=self._max_distance,
        )

        _inf = float(np.inf)
        task_lows = []
        task_highs = []
        if self.usbl is not None:
            ub = self.usbl.observation_bounds
            task_lows.append(ub.low)
            task_highs.append(ub.high)
        # 任务观测：USBL(optional) + body-frame relative velocity(3)
        # + distance_error + closing_speed + stable_steps。
        # 速度/误差/closing_speed 为 raw 物理量 → ±inf；stable_steps 是计数 → [0, +inf)。
        task_lows.append(
            np.array([-_inf, -_inf, -_inf, -_inf, -_inf, 0.0], dtype=np.float32)
        )
        task_highs.append(
            np.array([_inf, _inf, _inf, _inf, _inf, _inf], dtype=np.float32)
        )
        task_bounds = ObsBounds(
            low=np.concatenate(task_lows),
            high=np.concatenate(task_highs),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        self._target_position = np.zeros(3, dtype=np.float64)
        self._target_velocity = np.zeros(3, dtype=np.float64)
        self._target_heading = 0.0
        self._target_phase = 0.0
        self._tracking_stable_steps = 0
        self._lost_target_steps = 0
        self._target_measurement: Optional[Dict[str, float]] = None
        self._target_collision = False
        self._closing_speed = 0.0
        self._relative_speed = 0.0
        self._distance_to_target = float("inf")
        self._distance_error = float("inf")

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在移动目标后方附近出生，初始航向大致跟随目标。"""
        state = np.zeros(12)

        # heading_unit 是目标运动方向；lateral_unit 用于给初始位置加入横向误差。
        heading_unit = np.array(
            [
                np.cos(self._target_heading),
                np.sin(self._target_heading),
                0.0,
            ]
        )
        lateral_unit = np.array(
            [
                -heading_unit[1],
                heading_unit[0],
                0.0,
            ]
        )

        spawn_distance = self._target_distance + self.np_random.uniform(-2.0, 2.0)
        lateral_offset = self.np_random.uniform(-4.0, 4.0)

        # 车辆放在目标后方，模拟“追踪目标”的自然初始构型。
        vehicle_pos = (
            self._target_position - heading_unit * spawn_distance + lateral_unit * lateral_offset
        )
        vehicle_pos[2] = self._target_position[2] + self.np_random.uniform(-1.5, 1.5)
        vehicle_pos = self._clip_position_to_world(vehicle_pos)

        state[0:3] = vehicle_pos
        state[5] = self._target_heading + self.np_random.uniform(-0.25, 0.25)
        state[6] = np.clip(self._target_speed, 0.3, 1.5)
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """采样目标初始相位/航向/位置，并清空追踪状态。"""
        self._target_phase = float(self.np_random.uniform(0.0, 2.0 * np.pi))
        self._target_heading = float(self.np_random.uniform(-np.pi, np.pi))

        self._target_position = self._sample_target_position()
        self._target_velocity = self._compute_target_velocity(phase=self._target_phase)

        self._tracking_stable_steps = 0
        self._lost_target_steps = 0
        self._target_measurement = None
        self._target_collision = False
        self._distance_to_target = float("inf")
        self._distance_error = float("inf")
        self._closing_speed = 0.0
        self._relative_speed = 0.0
        self._sonar_ranges = None

        if self.usbl is not None:
            self.usbl.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self.reward_model.reset()

        return {
            "task_name": self.task_name,
            "target_distance": self._target_distance,
            "distance_tolerance": self._distance_tolerance,
            "max_distance": self._max_distance,
            "motion_pattern": self._motion_pattern,
        }

    def _on_reset_complete(self) -> None:
        # 首帧 observation 需要 USBL/FLS 和 tracking state 都已刷新。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )
        self._refresh_tracking_state()

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """推进目标运动并刷新追踪状态。"""
        self._advance_target()
        self._refresh_tracking_state()

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        measurement = self._target_measurement or {
            # fallback 只用于防御式构造 state_dict；正常 reset 后会有 measurement。
            "range": 1.0,
            "azimuth": 0.0,
            "elevation": 0.0,
            "quality": 0.0,
            "detected": False,
        }

        return {
            # 本任务以仿真时间作为 progress 标量
            "progress": self.current_time,
            "target_position": self._target_position.copy(),
            "target_velocity": self._target_velocity.copy(),
            "distance_to_target": self._distance_to_target,
            # distance_error = 实际距离 - 期望距离，保留符号用于 reward 判断过近/过远。
            "distance_error": self._distance_error,
            "target_detected": bool(
                self._target_measurement and self._target_measurement["detected"]
            ),
            "target_quality": (
                0.0 if self._target_measurement is None else self._target_measurement["quality"]
            ),
            "tracking_stable_steps": self._tracking_stable_steps,
            "lost_target_steps": self._lost_target_steps,
            "closing_speed": self._closing_speed,
            # relative_speed 是相对速度模长；closing_speed 是沿目标连线方向的投影。
            "relative_speed": self._relative_speed,
            "target_collision": self._target_collision,
            "azimuth_error": float(measurement["azimuth"]),
            "elevation_error": float(measurement["elevation"]),
            "tracking_success": self._tracking_stable_steps >= self._hold_duration,
        }

    def _build_task_observation(self) -> list:
        """构造 USBL 测量、体坐标相对速度和稳定追踪进度观测。"""
        parts = []
        if self.usbl is not None:
            if self._target_measurement is None or self._target_position is None:
                parts.append(
                    # 没有测量时填 max_range + 低质量，避免观测维度变化。
                    np.array(
                        [
                            self.usbl.config.max_range,
                            0.0,
                            0.0,
                            0.0,
                        ],
                        dtype=np.float32,
                    )
                )
            else:
                parts.append(
                    self.usbl.to_observation(
                        self.vehicle.position,
                        self.vehicle.attitude,
                        self._target_position,
                        self.np_random,
                    )
                )

        rel_vel_body = self._compute_relative_velocity_body()
        # body-frame 相对速度比 world-frame 更适合策略直接学习“目标相对我怎么动”。
        parts.append(rel_vel_body.astype(np.float32))
        parts.append(np.array([self._distance_error], dtype=np.float32))
        parts.append(np.array([self._closing_speed], dtype=np.float32))
        parts.append(np.array([float(self._tracking_stable_steps)], dtype=np.float32))
        return parts

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        reward_weights = self.env_config.reward_weights or {}

        total_reward = 0.0
        reward_info: Dict[str, float] = {}

        for component_name, component_value in reward_components.items():
            # 当前目标追踪默认所有 reward component 启用；权重由配置统一控制。
            weight = reward_weights.get(component_name, 1.0)
            weighted_value = component_value * weight
            total_reward += weighted_value
            reward_info[f"r_{component_name}"] = weighted_value
            reward_info[f"r_{component_name}_raw"] = component_value

        reward_info.update(detail_info)
        reward_info["total"] = total_reward
        return total_reward, reward_info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """连续稳定追踪达到 hold_duration 后成功。"""
        if self._tracking_stable_steps >= self._hold_duration:
            self.termination_tracker.set_success(
                distance_to_target=state_dict.get("distance_to_target", 0.0),
                stable_steps=self._tracking_stable_steps,
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """距离过远、失联太久、撞上目标或通用安全条件触发时截断。"""
        if state_dict.get("distance_to_target", float("inf")) > self._max_distance:
            self.termination_tracker.set_truncated(
                TerminationReason.OUT_OF_BOUNDS,
                distance_to_target=state_dict.get("distance_to_target", float("inf")),
                max_distance=self._max_distance,
            )
            return True

        if self._lost_target_steps > self._lost_steps_limit:
            # lost target 使用连续计数，避免单步 USBL 掉测就失败。
            self.termination_tracker.set_truncated(
                TerminationReason.PROGRESS_STALLED,
                lost_target_steps=self._lost_target_steps,
                lost_steps_limit=self._lost_steps_limit,
            )
            return True

        if state_dict.get("target_collision", False):
            self.termination_tracker.set_truncated(
                TerminationReason.COLLISION_OBSTACLE,
                distance_to_target=state_dict.get("distance_to_target", 0.0),
                target_collision_distance=self._target_collision_distance,
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> "TerminationReason":
        return self.termination_tracker.reason

    # ------------------------------------------------------------------
    # 目标状态更新
    # ------------------------------------------------------------------

    def _sample_target_position(self) -> np.ndarray:
        """在世界边界内采样目标初始位置。"""
        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
        else:
            x_min, x_max = -150.0, 150.0
            y_min, y_max = -150.0, 150.0

        # 留出 margin，避免目标一开始就在边界附近，导致马上反弹或出界。
        margin = max(self._spawn_radius + self._max_distance * 0.5, 20.0)
        x = self.np_random.uniform(x_min + margin, x_max - margin)
        y = self.np_random.uniform(y_min + margin, y_max - margin)
        z_min, z_max = self._target_z_bounds(x, y)
        z = self.np_random.uniform(z_min, z_max)

        pos = np.array([x, y, z], dtype=np.float64)
        return self._clip_position_to_world(pos)

    def _compute_target_velocity(self, phase: Optional[float] = None) -> np.ndarray:
        """根据运动模式和相位生成目标速度。"""
        phase = self._target_phase if phase is None else phase

        # 速度和竖直速度都带低频变化，避免目标运动退化成完全恒速直线。
        speed_mod = 0.15 * np.sin(phase)
        speed = np.clip(self._target_speed + speed_mod, 0.3, self._max_target_speed)

        if self._motion_pattern == "patrol":
            heading = self._target_heading + 0.35 * np.sin(phase)
        else:
            heading = self._target_heading

        vertical_velocity = self._vertical_rate * np.sin(0.5 * phase)

        return np.array(
            [
                speed * np.cos(heading),
                speed * np.sin(heading),
                vertical_velocity,
            ],
            dtype=np.float64,
        )

    def _advance_target(self) -> None:
        """推进目标一小步，并处理边界反弹。"""
        dt = self.env_config.step_size
        self._target_phase += dt

        self._target_heading += self.np_random.normal(0.0, self._heading_noise_std) * dt
        self._target_velocity = self._compute_target_velocity()
        self._target_position = self._target_position + self._target_velocity * dt
        self._target_position, self._target_velocity = self._apply_target_bounds(
            self._target_position,
            self._target_velocity,
        )
        self._target_heading = float(np.arctan2(self._target_velocity[1], self._target_velocity[0]))

    def _apply_target_bounds(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """把目标限制在世界内；撞到边界时反转对应速度分量。"""
        pos = np.array(position, copy=True, dtype=np.float64)
        vel = np.array(velocity, copy=True, dtype=np.float64)

        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
        else:
            x_min, x_max = -150.0, 150.0
            y_min, y_max = -150.0, 150.0

        if pos[0] < x_min or pos[0] > x_max:
            pos[0] = np.clip(pos[0], x_min, x_max)
            vel[0] *= -1.0
        if pos[1] < y_min or pos[1] > y_max:
            pos[1] = np.clip(pos[1], y_min, y_max)
            vel[1] *= -1.0

        z_min, z_max = self._target_z_bounds(pos[0], pos[1])
        if pos[2] < z_min or pos[2] > z_max:
            pos[2] = np.clip(pos[2], z_min, z_max)
            vel[2] *= -1.0

        return pos, vel

    def _target_z_bounds(self, x: float, y: float) -> Tuple[float, float]:
        """目标深度采样/反弹边界，结合世界边界、任务深度范围和地形余量。"""
        if self.bounds is not None:
            world_min_z, world_max_z = self.bounds.operational_z_range
        else:
            world_min_z, world_max_z = -50.0, -5.0

        cfg_min_z = min(self._target_depth_range)
        cfg_max_z = max(self._target_depth_range)
        z_min = max(world_min_z, cfg_min_z)
        z_max = min(world_max_z, cfg_max_z)

        if self.terrain is not None:
            # 目标保持离底至少 6m，避免把 AUV 引到碰撞边缘。
            z_min = max(z_min, self.terrain.get_seafloor_z(x, y) + 6.0)

        if z_min >= z_max:
            # 极端地形下退回到世界可操作范围，但仍保留最小 1m 采样宽度。
            z_min = world_min_z
            z_max = world_max_z
            if self.terrain is not None:
                z_min = max(z_min, self.terrain.get_seafloor_z(x, y) + 6.0)
            if z_min >= z_max:
                z_min = min(z_min, world_max_z - 1.0)
                z_max = world_max_z

        return float(z_min), float(z_max)

    def _clip_position_to_world(self, position: np.ndarray) -> np.ndarray:
        """裁剪车辆初始位置，保证不穿越边界或海底。"""
        pos = np.array(position, copy=True, dtype=np.float64)

        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
            z_min, z_max = self.bounds.operational_z_range
            pos[0] = np.clip(pos[0], x_min, x_max)
            pos[1] = np.clip(pos[1], y_min, y_max)
            pos[2] = np.clip(pos[2], z_min, z_max)

        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(pos[0], pos[1])
            pos[2] = max(pos[2], seafloor_z + 3.0)

        return pos

    def _refresh_tracking_state(self) -> None:
        """刷新所有追踪状态缓存。"""
        if self.usbl is not None:
            self._target_measurement = self.usbl.measure(
                self.vehicle.position,
                self.vehicle.attitude,
                self._target_position,
                self.np_random,
            )
        else:
            self._target_measurement = {
                "range": 0.0,
                "azimuth": 0.0,
                "elevation": 0.0,
                "quality": 0.0,
                "detected": False,
            }

        rel_world = self._target_position - self.vehicle.position
        self._distance_to_target = float(np.linalg.norm(rel_world))
        self._distance_error = self._distance_to_target - self._target_distance

        rel_vel_world = self._compute_relative_velocity_world()
        self._relative_speed = float(np.linalg.norm(rel_vel_world))

        if self._distance_to_target > 1e-6:
            # closing_speed > 0 表示目标相对 AUV 沿连线方向远离，< 0 表示接近。
            self._closing_speed = float(np.dot(rel_vel_world, rel_world) / self._distance_to_target)
        else:
            self._closing_speed = 0.0

        self._target_collision = self._distance_to_target <= self._target_collision_distance

        if self._target_measurement["detected"]:
            # 检测恢复后 lost counter 立即清零。
            self._lost_target_steps = 0
        else:
            self._lost_target_steps += 1

        if self._is_tracking_stable():
            self._tracking_stable_steps += 1
        else:
            self._tracking_stable_steps = 0

    def _is_tracking_stable(self) -> bool:
        """是否满足距离、方位、俯仰三个稳定追踪条件。"""
        if self._target_measurement is None or not self._target_measurement["detected"]:
            return False

        if abs(self._distance_error) > self._distance_tolerance:
            return False

        if abs(self._target_measurement["azimuth"]) > self._azimuth_tolerance:
            return False

        if abs(self._target_measurement["elevation"]) > self._elevation_tolerance:
            return False

        return True

    def _compute_relative_velocity_world(self) -> np.ndarray:
        """目标相对 AUV 的世界坐标速度。"""
        return self._target_velocity - self.vehicle.velocity

    def _compute_relative_velocity_body(self) -> np.ndarray:
        """目标相对 AUV 的机体系速度。"""
        R = Rzyx(*self.vehicle.attitude)
        return R.T @ self._compute_relative_velocity_world()

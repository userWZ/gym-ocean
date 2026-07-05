"""
对接任务环境 v3。

目标：接近并与目标站对接。
成功：以正确的对准角度和安全速度（≤ max_contact_velocity）进入对接区域。
失败：碰撞、距离过远、或超速接触。

v3 改进（基于 Palomeras & Ridao 2024 论文）：
- 漏斗几何对接质量评估（基于 Esteba et al. 2021 的几何度量）
- 接触速度约束（max_contact_velocity，默认 0.3 m/s）
- 区分「成功对接」与「超速碰撞对接站」
- 改进的奖励函数：用几何质量替代固定对接奖金

保留特性（v2）：
- USBL 声学定位
- 体坐标系下的接近速度分解
- 距离感知的对准惩罚
- 进近走廊信息
- 难度分级初始化

实现阅读提示：
- docking_station 描述对接站几何；_docking_position 是本回合实际对接点。
- _update_task() 同时计算距离、对准、接触速度、漏斗质量和走廊偏差，这些字段
  是 reward / termination / info 共用的状态合同。
- terminal 难度只改变初始化分布，用来做最终软接触 benchmark；成功阈值不变。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ...utils import geomutils
from .rewards import DockingReward, DockingRewardV4
from ..components.observation import (
    ObsBounds,
    USBL,
    USBLConfig,
)


class DockingEnv(BaseAUVEnv):
    """
    对接任务环境 v3（含漏斗几何质量评估 + 接触速度约束）。

    观测空间 (~22D without FLS, ~46D with FLS):
        - 载具状态 (9D): 线速度 + 姿态 + 角速度 (m/s, rad, rad/s)
        - 声学信标 (4D): range(m) + azimuth(rad) + elevation(rad) + quality
        - 接近速度 (2D): 纵向速度 + 横向速度 (m/s)
        - 走廊偏差 (1D): 偏离接近锥角度 (rad)
        - 距离 (1D): 到对接点距离 (m)
        - 海流速度 (3D, optional): NED (m/s)
        - FLS 声纳 (24D, optional): 距离 (m)
        - 能量状态 (3D, optional): 功率(W) + 能量(J) + 效率

    对接成功条件:
        - 距离 ≤ docking_distance
        - 对准误差 ≤ alignment_threshold
        - 接触速度 ≤ max_contact_velocity (默认 0.3 m/s)
    """

    task_name = "docking"

    REWARD_SCHEMA = {
        "distance": (3.0, False),
        "alignment": (1.0, True),
        "speed": (0.3, True),
        "corridor": (0.5, False),
        "attitude_guard": (0.0, True),
        "collision": (20.0, True),
        "out_of_bounds": (80.0, True),
        "contact": (200.0, False),
    }

    def __init__(self, docking_position: Optional[np.ndarray] = None, *args, **kwargs):
        self._external_docking_position = docking_position
        super().__init__(*args, **kwargs)

        self._docking_distance_threshold = self.task_config.docking_distance
        self._alignment_threshold = np.deg2rad(self.task_config.alignment_threshold)
        self._max_distance = self.task_config.max_distance
        self._cruise_speed = self.task_config.cruise_speed
        self._max_contact_velocity = self.task_config.max_contact_velocity
        self._difficulty = self.task_config.difficulty

        self._reward_weights = self._load_reward_weights()

        cone_cfg = self.task_config.approach_cone or {}
        cone_angle = cone_cfg.get("angle", 30) if isinstance(cone_cfg, dict) else 30

        funnel_cfg = getattr(self.task_config, "funnel", None) or {}
        funnel_half_length = funnel_cfg.get("half_length", 2.0)
        funnel_half_width = funnel_cfg.get("half_width", 0.5)

        reward_cfg = self.env_config.reward_configs.get("docking", {})
        reward_version = reward_cfg.get("version", "v3")
        reward_cls = DockingRewardV4 if reward_version == "v4" else DockingReward
        reward_kwargs = {"config": reward_cfg} if reward_cls is DockingRewardV4 else {}
        reward_kwargs["distance_reward_mode"] = reward_cfg.get("distance_reward_mode", "legacy")

        # v3 和 v4 共用同一组几何量。v4 只增加 terminal-readiness 和 overspeed
        # guard，不改成功判定，从而可直接对比 reward shaping 对训练的影响。
        self.reward_model = reward_cls(
            weights=self._reward_weights,
            docking_distance_threshold=self._docking_distance_threshold,
            alignment_threshold=self._alignment_threshold,
            max_distance=self._max_distance,
            cruise_speed=self._cruise_speed,
            max_contact_velocity=self._max_contact_velocity,
            max_roll=self.max_roll,
            max_pitch=self.max_pitch,
            attitude_guard_soft_ratio=reward_cfg.get("attitude_guard_soft_ratio", 0.7),
            approach_cone_angle=cone_angle,
            funnel_half_length=funnel_half_length,
            funnel_half_width=funnel_half_width,
            **reward_kwargs,
        )
        self._reward_version = reward_version

        self._docking_position = self._external_docking_position
        self._approach_phase = "approach"

        if self.task_config.enable_usbl:
            # USBL 提供相对信标测量；无噪声 preset 常用于训练 sanity，带噪声 preset
            # 用于评估鲁棒性。
            usbl_preset = getattr(self.task_config, "beacon_noise", "no_noise")
            usbl_cfg = USBLConfig.from_dict({"preset": usbl_preset})
            self.usbl = USBL(usbl_cfg)
        else:
            self.usbl = None

        self._init_fls()
        self._init_dvl()

        _inf = float(np.inf)
        task_lows = []
        task_highs = []
        if self.usbl is not None:
            ub = self.usbl.observation_bounds
            task_lows.append(ub.low)
            task_highs.append(ub.high)
        # 任务观测固定为：approach_speed、lateral_speed、cone_deviation、distance。
        # 速度（raw m/s）→ ±inf；cone_deviation 是角度 → [0, π]；distance（m）→ [0, +inf)。
        task_lows.append(np.array([-_inf, -_inf, 0.0, 0.0], dtype=np.float32))
        task_highs.append(np.array([_inf, _inf, float(np.pi), _inf], dtype=np.float32))
        task_bounds = ObsBounds(
            low=np.concatenate(task_lows),
            high=np.concatenate(task_highs),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        self._corridor_info: Dict[str, float] = {}
        self._dock_distance: float = self._max_distance
        self._load_docking_station_config()

    def _initialize_vehicle_state(self) -> np.ndarray:
        """根据难度在对接站入口方向上初始化 AUV。"""
        state = np.zeros(12)

        if self._docking_position is None:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state

        approach_dir = self.docking_station["approach_direction"]

        # 难度只控制“离入口多远、横向偏多少、朝向误差多大”。成功阈值
        # docking_distance/alignment/max_contact_velocity 不随难度变化。
        # "terminal" 专门把初始状态放到漏斗附近，隔离最终刹车和软接触动作。
        if self._difficulty == "terminal":
            distance = self.np_random.uniform(1.5, 4.0)
            lateral_offset = self.np_random.uniform(-0.6, 0.6)
            heading_offset = self.np_random.uniform(-np.pi / 18, np.pi / 18)
            initial_surge = 0.2
        elif self._difficulty == "easy":
            distance = self.np_random.uniform(3, 8)
            lateral_offset = self.np_random.uniform(-1.5, 1.5)
            heading_offset = self.np_random.uniform(-np.pi / 8, np.pi / 8)
            initial_surge = 0.5
        elif self._difficulty == "hard":
            distance = self.np_random.uniform(20, 40)
            lateral_offset = self.np_random.uniform(-10, 10)
            heading_offset = self.np_random.uniform(-np.pi, np.pi)
            initial_surge = 0.5
        else:  # medium (default)
            distance = self.np_random.uniform(10, 25)
            lateral_offset = self.np_random.uniform(-5, 5)
            heading_offset = self.np_random.uniform(-np.pi / 3, np.pi / 3)
            initial_surge = 0.5

        base_pos = self._docking_position - approach_dir * distance

        # lateral_offset 沿 approach_dir 的水平垂线施加；这样不同 docking_station
        # 朝向下的“偏左/偏右”语义一致。
        if np.isclose(approach_dir[0], 0) and np.isclose(approach_dir[1], 0):
            perpendicular = np.array([1.0, 0.0, 0.0])
        else:
            perpendicular = np.array([-approach_dir[1], approach_dir[0], 0.0])
        perpendicular = perpendicular / (np.linalg.norm(perpendicular) + 1e-8)
        base_pos += perpendicular * lateral_offset

        state[0:3] = base_pos

        # Heading roughly toward the dock (not completely random)
        ideal_heading = np.arctan2(approach_dir[1], approach_dir[0])
        state[5] = ideal_heading + heading_offset

        state[6] = initial_surge  # initial surge velocity
        return state

    def _load_docking_station_config(self) -> None:
        """从 task_config 读取对接站几何和可视化参数。"""
        station_config = self.task_config.docking_station or {}

        # docking_station 字典保持简单结构，方便渲染器和 reward 读取；更复杂的
        # 几何计算放在 _compute_* 辅助函数里。
        self.docking_station = {
            "type": station_config.get("type", "cylinder"),
            "radius": station_config.get("radius", 3.0),
            "height": station_config.get("height", 2.0),
            "dock_opening": station_config.get(
                "dock_opening",
                {
                    "radius": 1.5,
                    "depth": 2.0,
                },
            ),
            "approach_cone": self.task_config.approach_cone
            or station_config.get(
                "approach_cone",
                {
                    "length": 15.0,
                    "angle": 30,
                    "visible": True,
                },
            ),
            "beacons": self.task_config.beacons
            or station_config.get(
                "beacons",
                {
                    "count": 4,
                    "radius": 0.4,
                    "color": "yellow",
                },
            ),
            "approach_direction": np.array([1, 0, 0]),
            "randomization": self.task_config.randomization
            or station_config.get(
                "randomization",
                {
                    "enabled": False,
                    "position": {"x_range": [30, 100], "y_range": [-50, 50], "z_range": [-40, -15]},
                    "direction": {"mode": "fixed", "fixed_direction": [1, 0, 0]},
                },
            ),
        }

    def _load_reward_weights(self) -> Dict[str, float]:
        """加载奖励权重，并按 schema 统一处理奖励/惩罚符号。"""
        config_weights = self.env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        """随机化对接站并重置本回合传感器/奖励状态。"""
        # docking station 随机化必须早于车辆出生点初始化，因为
        # _initialize_vehicle_state() 会沿 approach_direction 放置 AUV。
        self._randomize_docking_station()
        self._approach_phase = "approach"
        self._dock_distance = self._max_distance
        self.reward_model.reset()
        if self.usbl is not None:
            self.usbl.reset()
        self._corridor_info = {}
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()

        return {
            "task_name": self.task_name,
            "docking_position": self._docking_position.tolist(),
            "docking_distance_threshold": self._docking_distance_threshold,
            "alignment_threshold": np.rad2deg(self._alignment_threshold),
            "max_distance": self._max_distance,
            "approach_direction": self.docking_station["approach_direction"].tolist(),
            "difficulty": self._difficulty,
            "reward_version": self._reward_version,
        }

    def _randomize_docking_station(self) -> None:
        """根据 randomization 配置采样本回合对接点和进近方向。"""
        rand_config = self.docking_station.get("randomization", {})

        if self._external_docking_position is not None:
            # 外部显式传入 docking_position 时完全跳过位置随机化，方便复现实验
            # 或单元测试固定几何。
            self._docking_position = np.asarray(self._external_docking_position)
        elif rand_config.get("enabled", False):
            pos_config = rand_config.get("position", {})
            x = self.np_random.uniform(*pos_config.get("x_range", [30, 100]))
            y = self.np_random.uniform(*pos_config.get("y_range", [-50, 50]))
            z = self.np_random.uniform(*pos_config.get("z_range", [-40, -15]))
            self._docking_position = np.array([x, y, z])
        else:
            self._docking_position = np.zeros(3)

        if rand_config.get("enabled", False):
            dir_config = rand_config.get("direction", {})
            mode = dir_config.get("mode", "fixed")
            if mode == "random_horizontal":
                # 水平随机方向用于常规 2D 进近，避免 pitch 维度过早增加难度。
                angle = self.np_random.uniform(0, 2 * np.pi)
                self.docking_station["approach_direction"] = np.array(
                    [np.cos(angle), np.sin(angle), 0]
                )
            elif mode == "random_3d":
                # 3D 随机方向会同时考验 yaw 和 pitch 对准，通常用于较难评估。
                yaw = self.np_random.uniform(0, 2 * np.pi)
                pitch_range = dir_config.get("pitch_range", [-15, 15])
                pitch = np.deg2rad(self.np_random.uniform(*pitch_range))
                self.docking_station["approach_direction"] = np.array(
                    [
                        np.cos(yaw) * np.cos(pitch),
                        np.sin(yaw) * np.cos(pitch),
                        np.sin(pitch),
                    ]
                )
            else:
                self.docking_station["approach_direction"] = np.array(
                    dir_config.get("fixed_direction", [1, 0, 0])
                )
        else:
            self.docking_station["approach_direction"] = np.array([1, 0, 0])

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        if self._docking_position is None:
            return {}
        # 障碍物生成器可用 docking_position 避开对接口，避免一开局把终点堵死。
        return {
            "reference_points": np.asarray([self._docking_position]),
        }

    def _on_reset_complete(self) -> None:
        # 首帧 observation 需要 corridor/FLS 已经可用；这些量依赖车辆出生点。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )
        self._corridor_info = self._compute_approach_corridor_info()

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """刷新对接几何状态，返回 reward/termination/info 共用字段。"""
        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        self._dock_distance = distance
        alignment_error = self._compute_alignment_error()

        self._corridor_info = self._compute_approach_corridor_info()

        # Phase transitions 只用于 info/诊断，不直接触发 terminated/truncated。
        # 训练曲线里可用 approach_phase 判断策略是否已经进入终端对准区。
        if (
            distance <= self._docking_distance_threshold * 3
            and alignment_error <= self._alignment_threshold * 2
        ):
            self._approach_phase = "alignment"
        if (
            distance <= self._docking_distance_threshold * 1.5
            and alignment_error <= self._alignment_threshold * 1.5
        ):
            self._approach_phase = "docking"

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        # contact_speed 使用世界速度模长，代表真实撞入漏斗/对接站时的速度。
        # 它比 approach_speed 更保守：即使横向速度很大，也会触发 overspeed guard。
        contact_speed = float(np.linalg.norm(self.vehicle.velocity))
        entry_angle = self._compute_entry_angle()

        max_dist = max(distance, self._max_distance)

        return {
            # progress 是距离型稀疏进度，只用于统计和轻量 shaping；真正成功仍
            # 由 distance + alignment + contact_speed 三条件共同决定。
            "progress": max(0.0, 1 - distance / max(1.0, max_dist)),
            "docking_distance": distance,
            "docking_alignment": alignment_error,
            "approach_phase": self._approach_phase,
            "approach_speed": self._corridor_info.get("approach_speed", 0.0),
            "lateral_speed": self._corridor_info.get("lateral_speed", 0.0),
            "cone_deviation": self._corridor_info.get("cone_deviation", np.pi),
            "along_distance": self._corridor_info.get("along_distance", distance),
            "lateral_distance": self._corridor_info.get("lateral_distance", 0.0),
            "contact_speed": contact_speed,
            "entry_angle": entry_angle,
            "docking_position": self._docking_position,
        }

    def _build_task_observation(self) -> list:
        """构造 docking 任务专属观测片段。"""
        parts = []
        if self.usbl is not None:
            if self._docking_position is not None:
                parts.append(
                    self.usbl.to_observation(
                        self.vehicle.position,
                        self.vehicle.attitude,
                        self._docking_position,
                        self.np_random,
                    )
                )
            else:
                parts.append(np.zeros(self.usbl.observation_size, dtype=np.float32))

        approach_speed = self._corridor_info.get("approach_speed", 0.0)
        lateral_speed = self._corridor_info.get("lateral_speed", 0.0)
        cone_dev = self._corridor_info.get("cone_deviation", np.pi)

        # 观测顺序必须和 __init__ 中 task_bounds 的拼接顺序一致：
        # USBL(optional) → approach/lateral speed → cone deviation → distance。
        parts.append(np.array([approach_speed, lateral_speed], dtype=np.float32))
        parts.append(np.array([cone_dev], dtype=np.float32))
        parts.append(np.array([self._dock_distance], dtype=np.float32))
        return parts

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        return self.reward_model.compute(state_dict, action)

    def _compute_alignment_error(self) -> float:
        """计算当前姿态与“指向对接点”的最大角误差。"""
        if self._docking_position is None:
            return 0.0
        direction = self._docking_position - self.vehicle.position
        horizontal = np.linalg.norm(direction[:2]) + 1e-8
        desired_heading = np.arctan2(direction[1], direction[0])
        desired_pitch = np.arctan2(-direction[2], horizontal)

        heading_error = abs(geomutils.ssa(self.vehicle.heading - desired_heading))
        pitch_error = abs(geomutils.ssa(self.vehicle.pitch - desired_pitch))
        # 用 max 而不是加权和：yaw 或 pitch 任一维偏太多都不应判为对准。
        return max(heading_error, pitch_error)

    def _compute_approach_corridor_info(self) -> Dict[str, float]:
        """计算 AUV 相对理想进近走廊的位置和速度信息。"""
        if self._docking_position is None:
            return {
                "cone_deviation": np.pi,
                "approach_speed": 0.0,
                "lateral_speed": 0.0,
                "along_distance": 0.0,
                "lateral_distance": 0.0,
            }

        rel = self._docking_position - self.vehicle.position
        approach_dir = self.docking_station["approach_direction"]

        # along > 0 表示 AUV 位于对接站入口方向外侧；along <= 0 说明已经越过
        # 入口平面，cone_deviation 直接视为最坏。
        along = float(np.dot(rel, approach_dir))
        lateral_vec = rel - along * approach_dir
        lateral_dist = float(np.linalg.norm(lateral_vec))

        if along > 0:
            cone_deviation = np.arctan2(lateral_dist, along)
        else:
            cone_deviation = np.pi

        # 速度同样投影到进近轴上：approach_speed 越接近正向 cruise 代表越像
        # 沿漏斗中轴推进；lateral_speed 代表擦碰风险。
        vel_world = self.vehicle.velocity
        approach_speed = float(np.dot(vel_world, approach_dir))
        lateral_vel = vel_world - approach_speed * approach_dir
        lateral_speed = float(np.linalg.norm(lateral_vel))

        return {
            "cone_deviation": cone_deviation,
            "approach_speed": approach_speed,
            "lateral_speed": lateral_speed,
            "along_distance": along,
            "lateral_distance": lateral_dist,
        }

    def _compute_entry_angle(self) -> float:
        """
        计算 AUV 航向相对漏斗中轴的入射角 (rad)。

        入射角 = 0 表示完美沿进近方向入射；
        绝对值越大表示偏离越严重。
        """
        if self._docking_position is None:
            return 0.0
        approach_dir = self.docking_station["approach_direction"]
        heading = self.vehicle.heading
        approach_heading = np.arctan2(approach_dir[1], approach_dir[0])
        return float(geomutils.ssa(heading - approach_heading))

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功终止：进入对接区、姿态对准、接触速度安全。"""
        distance = state_dict.get("docking_distance", float("inf"))
        alignment = state_dict.get("docking_alignment", float("inf"))
        contact_speed = state_dict.get("contact_speed", float("inf"))

        in_dock_zone = (
            distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold
        )
        if in_dock_zone and contact_speed <= self._max_contact_velocity:
            # 只在真正成功时调用 set_success；episode_summary.success 由
            # TerminationTracker 的 success 标志派生。
            self.termination_tracker.set_success(
                contact_speed=contact_speed,
                docking_distance=distance,
                alignment_error=alignment,
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """失败截断：离站过远、超速接触、或通用安全条件触发。"""
        distance = state_dict.get("docking_distance", float("inf"))
        alignment = state_dict.get("docking_alignment", float("inf"))
        contact_speed = state_dict.get("contact_speed", float("inf"))

        if distance > self._max_distance:
            # max_distance 是任务失败边界，不是 observation distance 的硬裁剪。
            self.termination_tracker.set_truncated(
                TerminationReason.OUT_OF_BOUNDS,
                docking_distance=distance,
                max_distance=self._max_distance,
            )
            return True

        in_dock_zone = (
            distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold
        )
        if in_dock_zone and contact_speed > self._max_contact_velocity:
            # 超速进入对接区属于“到达终点但失败”，与普通碰撞区分开，
            # 便于评估 final-approach 策略是否学会刹车。
            self.termination_tracker.set_truncated(
                TerminationReason.CONTACT_OVERSPEED,
                contact_speed=contact_speed,
                max_contact_velocity=self._max_contact_velocity,
            )
            return True

        return self._check_base_truncation(state_dict)

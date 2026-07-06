"""
路径跟踪环境 v2。

目标：跟踪预定义的 QPMI 路径并到达终点。
成功：路径进度到达末端且距离终点 <= goal_threshold。
失败：碰撞或路径偏离过大。

v2 改进（以 TerrainFollowingEnv 为基准）：
- PathFollower + WaypointManager → PathProgressTracker
- 保留 FLS 障碍感知，统一到共享 observation 组件
- 精简奖励组件

实现阅读路线：
1. _task_reset() 生成 QPMI 路径并创建 PathProgressTracker。
2. _initialize_vehicle_state() 把 AUV 放在路径起点附近，并朝向第一个路径段。
3. _update_task() 每步刷新 tracker/FLS，返回 reward、termination 和 info 共用的任务状态。
4. _build_task_observation() 暴露路径横向/垂向/航向/俯仰/进度/终点距离；
   通用观测由 BaseAUVEnv 拼接。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathProgressTracker
from ..components.generation import PathGenerator
from ..components.observation import ObsBounds
from .rewards import PathFollowingReward


class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境 v2。

    观测空间:
        - 载具状态 (9维): 线速度 + 姿态 + 角速度
        - 海流速度 (3维, 可选)
        - 路径任务状态 (6维): cross_track / altitude / heading / pitch /
          progress_ratio / goal_distance
        - FLS 距离 (默认 24 维)

    奖励组件 (v2):
        - tracking: 路径跟踪（cross_track + heading + progress）
        - waypoint_bonus: 航点通过即时奖励
        - collision: 碰撞惩罚
    """

    task_name = "path_following"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 这些阈值既参与任务终止，也参与 reward/初始化。集中缓存为属性可避免
        # 在 step 热路径中反复穿透 task_config。
        self._max_cross_track_error = self.task_config.max_cross_track_error
        self._goal_threshold = self.task_config.goal_threshold
        self._acceptance_radius = self.task_config.waypoint_acceptance
        self._lookahead_distance = self.task_config.lookahead_distance
        self._cruise_speed = self.task_config.cruise_speed
        self._spawn_position_noise = float(
            getattr(self.task_config, "spawn_position_noise", 2.0)
        )
        self._spawn_heading_noise_rad = np.deg2rad(
            float(getattr(self.task_config, "spawn_heading_noise_deg", 15.0))
        )

        self.path_generator = PathGenerator()
        self.path = None
        self.waypoints = None
        self.tracker: Optional[PathProgressTracker] = None

        # PathFollowingReward 只接受归一化后的任务状态字段，不直接访问 env。
        # 这种隔离让 reward 单元测试可以只构造 state_dict。
        reward_configs = self.env_config.reward_configs
        self.reward_model = PathFollowingReward(
            tracking_cfg=reward_configs.get("tracking", {}),
            obstacle_cfg=reward_configs.get("obstacle_avoidance", {}),
            accept_rad=self._acceptance_radius,
            control_cfg=reward_configs.get("control_quality", {}),
            stability_cfg=reward_configs.get("motion_stability", {}),
        )

        self._init_fls()
        self._init_dvl()

        _PI = float(np.pi)
        # 任务观测包含路径相对几何状态；vehicle/current/FLS/DVL 等通用段由
        # BaseAUVEnv._build_obs_space() 按 observe_components 追加。
        task_bounds = ObsBounds(
            low=np.array([-np.inf, -np.inf, -_PI, -_PI, 0.0, 0.0], dtype=np.float32),
            high=np.array([np.inf, np.inf, _PI, _PI, 1.0, np.inf], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在路径起点附近随机化位置和朝向。

        噪声幅度由 ``task_config.spawn_position_noise`` 与
        ``spawn_heading_noise_deg`` 控制，必须与 ``lookahead_distance`` 协调：
        初始 cross-track 误差 > lookahead 会导致 LOS 制导饱和，几乎不可恢复。
        """
        state = np.zeros(12)
        waypoints = self.waypoints

        if waypoints is None or len(waypoints) == 0:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state

        # 位置噪声：xy 用相同幅度，z 用一半（深度变化更敏感）
        pos_noise = self._spawn_position_noise
        base_pos = waypoints[0].copy()
        base_pos[0] += self.np_random.uniform(-pos_noise, pos_noise)
        base_pos[1] += self.np_random.uniform(-pos_noise, pos_noise)
        base_pos[2] += self.np_random.uniform(-pos_noise * 0.4, pos_noise * 0.4)
        state[0:3] = base_pos

        # 航向噪声：默认 ±15°，确保 (lookahead, CTE, heading_err) 可解
        h_noise = self._spawn_heading_noise_rad
        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            state[5] = np.arctan2(delta[1], delta[0]) + self.np_random.uniform(
                -h_noise, h_noise
            )
        else:
            state[5] = self.np_random.uniform(-h_noise, h_noise)

        state[6] = self._cruise_speed * 0.5  # 初始 surge 速度
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """生成路径并初始化 PathProgressTracker。"""
        path_cfg = self.task_config.path
        if path_cfg.type != "none":
            # 所有随机采样都使用 self.np_random，保证 reset(seed=) 复现整条路径。
            self.path, self.waypoints = self.path_generator.generate(
                path_cfg,
                self.terrain,
                self.bounds,
                current=self.current,
                rng=self.np_random,
            )
        else:
            raise ValueError("PathFollowingEnv requires path.type != 'none'")

        self._validate_task_setup()

        # Tracker 是路径任务的核心状态机：负责投影到路径、推进航点、计算 LOS
        # heading/pitch 误差和 progress。环境本身只负责把结果转成 state_dict。
        self.tracker = PathProgressTracker(
            path=self.path,
            lookahead_distance=self._lookahead_distance,
            cruise_speed=self._cruise_speed,
            enable_speed_control=True,
        )

        self.reward_model.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self._sonar_ranges = None

        return {
            "task_name": self.task_name,
            "path_length": self.path.length,
            # reference_length 被 EnergyMonitor 用于“单位路径进度能耗”统计。
            "reference_length": self.path.length,
            "max_cross_track_error": self._max_cross_track_error,
            "goal_threshold": self._goal_threshold,
        }

    def _on_reset_complete(self) -> None:
        # reset 的首帧观测必须是传感器就绪后的状态，所以在车辆 reset 和障碍物
        # 生成之后立即做一次 FLS scan / tracker.update。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )
        self.tracker.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
        )

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """驱动 PathProgressTracker + sonar scan，返回任务状态字段。"""
        # tracker.update() 必须在奖励计算前执行；cross_track_error 和 progress
        # 都是基于积分后的 vehicle.position。
        self.tracker.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
        )
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        waypoint_info = {
            # waypoint_info 保留给 info/task_metrics，便于评估脚本画阶段进度或定位
            # “卡在哪个航点”。
            "current_waypoint_index": self.tracker.waypoint_index,
            "n_waypoints": self.tracker.n_waypoints,
            "all_reached": self.tracker.all_waypoints_reached,
            "goal_distance": self.tracker.get_distance_to_goal(self.vehicle.position),
        }
        progress_ratio = float(
            np.clip(self.tracker.progress / max(self.path.length, 1e-9), 0.0, 1.0)
        )
        progress_complete = waypoint_info["all_reached"]

        return {
            # progress 是沿路径弧长（米），比例值应显式用 progress/path_length 计算。
            "progress": self.tracker.progress,
            "progress_ratio": progress_ratio,
            "path_length": self.path.length,
            "cross_track_error": self.tracker.cross_track_error,
            "altitude_error": self.tracker.altitude_error,
            "heading_error": self.tracker.heading_error,
            "pitch_error": self.tracker.pitch_error,
            # reward 使用归一化误差，termination/info 保留 raw rad。这样既能稳定
            # 奖励量级，也不会丢失真实角度阈值语义。
            "chi_error": float(np.clip(self.tracker.heading_error / np.pi, -1.0, 1.0)),
            "upsilon_error": float(np.clip(self.tracker.pitch_error / np.pi, -1.0, 1.0)),
            "progress_complete": progress_complete,
            "goal_distance": waypoint_info["goal_distance"],
            "waypoints": waypoint_info,
        }

    def _build_task_observation(self) -> list:
        # 这里返回 raw 物理量 + 天然 [0, 1] 进度比例；缩放/归一化交给训练侧。
        progress_ratio = float(
            np.clip(self.tracker.progress / max(self.path.length, 1e-9), 0.0, 1.0)
        )
        goal_distance = self.tracker.get_distance_to_goal(self.vehicle.position)
        return [
            np.array(
                [
                    self.tracker.cross_track_error,
                    self.tracker.altitude_error,
                    self.tracker.heading_error,
                    self.tracker.pitch_error,
                    progress_ratio,
                    goal_distance,
                ],
                dtype=np.float32,
            )
        ]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励。"""
        if self.tracker.waypoint_just_passed:
            state_dict["waypoint_just_passed"] = True
            state_dict["waypoint_index"] = self.tracker._prev_waypoint_index
            state_dict["total_waypoints"] = self.tracker.n_waypoints
        else:
            state_dict["waypoint_just_passed"] = False

        components = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        enabled = (
            self.env_config.rewards
            if self.env_config.rewards is not None
            else list(components.keys())
        )
        weights = self.env_config.reward_weights or {}

        reward = 0.0
        info: Dict[str, float] = {}

        for name, raw_val in components.items():
            info[f"raw_{name}"] = raw_val
            if name in enabled:
                w = weights.get(name, 1.0)
                weighted = w * raw_val
                reward += weighted
                info[f"weighted_{name}"] = weighted

        info["total"] = reward
        return reward, info

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        return {
            "reference_path": self.path,
            "reference_points": self.waypoints,
        }

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功：路径进度完成且真实接近终点。"""
        goal_distance = state_dict.get("goal_distance", float("inf"))
        progress_complete = bool(state_dict.get("progress_complete", False))
        if (
            progress_complete
            and goal_distance <= self._goal_threshold
            and not self._has_hard_safety_failure(state_dict)
        ):
            self.termination_tracker.set_success(
                progress=state_dict.get("progress", 0),
                path_length=state_dict.get("path_length", 0),
                progress_ratio=state_dict.get("progress_ratio", 0),
                goal_distance=goal_distance,
                cross_track_error=state_dict.get("cross_track_error", 0),
                altitude_error=state_dict.get("altitude_error", 0),
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """失败：路径偏离 / 碰撞 / 姿态超限 / 步数用尽。"""
        if self.termination_tracker.check_path_deviation(
            state_dict,
            max_cross_track_error=self._max_cross_track_error,
        ):
            return True

        return self._check_base_truncation(state_dict)

    def _has_hard_safety_failure(self, state_dict: Dict[str, Any]) -> bool:
        """Success gate: hard safety failures must not be labeled successful."""
        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            return True

        cross_track_error = abs(state_dict.get("cross_track_error", 0.0))
        if cross_track_error > self._max_cross_track_error:
            return True

        attitude = state_dict.get("attitude", self.vehicle.attitude)
        attitude = np.asarray(attitude, dtype=float)
        if attitude.size >= 2 and (
            abs(attitude[0]) > self.max_roll or abs(attitude[1]) > self.max_pitch
        ):
            return True

        return False

    def get_termination_reason(self):
        return self.termination_tracker.reason

    def _validate_task_setup(self) -> None:
        """校验路径约束。"""
        if self.path is None:
            raise ValueError("PathFollowingEnv requires a generated path.")

        waypoints = getattr(self.path, "waypoints", None)
        if waypoints is None or len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required.")

        if not np.isfinite(waypoints).all():
            raise ValueError("Waypoints contain non-finite values.")

        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            z_vals = waypoints[:, 2]
            if (z_vals < z_min).any() or (z_vals > z_max).any():
                raise ValueError(
                    f"Waypoints z out of range [{z_min}, {z_max}], "
                    f"got [{z_vals.min()}, {z_vals.max()}]."
                )

        if self.terrain is not None:
            min_clearance = 3.0
            for i, wp in enumerate(waypoints):
                seafloor_z = self.terrain.get_seafloor_z(wp[0], wp[1])
                if (wp[2] - seafloor_z) < min_clearance:
                    raise ValueError(
                        f"Waypoint {i} too close to terrain "
                        f"(clearance={wp[2] - seafloor_z:.1f}m < {min_clearance}m)."
                    )

        segment_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        if (segment_lengths <= 0).any():
            raise ValueError("Waypoints must not contain zero-length segments.")

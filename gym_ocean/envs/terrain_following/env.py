"""
地形跟踪环境。

目标：在复杂海底地形上方保持目标高度并跟踪路径。
成功：到达最后一个航路点 / 距离终点 < goal_threshold。
失败：碰撞海底、路径偏离过大、姿态异常。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathProgressTracker
from ..components.generation import generate_terrain_following_waypoints
from ..components.observation import (
    build_heading_errors,
    component_bounds,
    ObsBounds,
)
from ..components import TerminationReason
from .rewards import TerrainFollowingReward
from ...utils.QPMI import QPMI


class TerrainFollowingEnv(BaseAUVEnv):
    """地形跟踪任务环境。

    观测空间 (~16 维):
        - 载具状态 (9维): 线速度 + 姿态 + 角速度
        - 海流速度 (3维, 可选)
        - 航向/俯仰误差 (2维)
        - 净空误差 (1维): clearance - target_clearance
        - 绝对净空高度 (1维)

    奖励组件:
        - tracking: 路径跟踪（cross_track + heading + progress）
        - clearance: 高度保持（连续势能场）
        - waypoint_bonus: 航点通过即时奖励
        - attitude: 姿态稳定性
    """

    task_name = "terrain_following"

    MAX_CLEARANCE_NORM = 30.0
    TERRAIN_PROFILE_NORM = 50.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._max_cross_track_error = self.task_config.max_cross_track_error
        self._goal_threshold = self.task_config.goal_threshold
        self._acceptance_radius = self.task_config.waypoint_acceptance

        self.path_length = self.task_config.path.spread
        self._clearance_range = self.task_config.clearance_range
        self._target_clearance = np.mean(self._clearance_range)
        self._n_waypoints = self.task_config.path.n_waypoints

        self.path = None
        self.waypoints = None
        self.tracker: Optional[PathProgressTracker] = None

        reward_configs = self.env_config.reward_configs
        clearance_cfg = dict(reward_configs.get("clearance", {}))
        clearance_cfg.setdefault("clearance_range", tuple(self._clearance_range))
        self.reward_model = TerrainFollowingReward(
            tracking_cfg=reward_configs.get("tracking", {}),
            clearance_cfg=clearance_cfg,
            obstacle_cfg=reward_configs.get("obstacle_avoidance", {}),
            target_clearance=self._target_clearance,
            accept_rad=self._acceptance_radius,
        )

        self._lookahead_distance = self.task_config.lookahead_distance
        self._cruise_speed = self.task_config.cruise_speed

        self._init_fls("terrain_profile")
        self._init_dvl()

        _PI = float(np.pi)
        MAX_C = self.MAX_CLEARANCE_NORM
        task_bounds = ObsBounds(
            low=np.array([-_PI, -_PI, -MAX_C, 0.0], dtype=np.float32),
            high=np.array([_PI, _PI, MAX_C, MAX_C], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _build_component_observation(self, component: str) -> np.ndarray:
        """地形跟踪中将 FLS range 转为相对地形剖面，避免把原始量程直接喂给策略。"""
        if component == "fls":
            return self._build_fls_terrain_profile_observation()
        return super()._build_component_observation(component)

    def _common_obs_bounds(self) -> ObsBounds:
        """FLS 组件在本任务中表示归一化地形相对高度，而不是原始距离。"""
        enabled = self._enabled_components()
        if not enabled:
            return ObsBounds(
                low=np.array([], dtype=np.float32), high=np.array([], dtype=np.float32)
            )

        low_parts = []
        high_parts = []
        for component in enabled:
            if component == "fls":
                low_parts.append(np.full(self.fls.n_beams, -1.0, dtype=np.float32))
                high_parts.append(np.full(self.fls.n_beams, 1.0, dtype=np.float32))
            else:
                bounds = component_bounds(component, fls=self.fls, dvl=self.dvl)
                low_parts.append(bounds.low)
                high_parts.append(bounds.high)

        return ObsBounds(low=np.concatenate(low_parts), high=np.concatenate(high_parts))

    def _build_fls_terrain_profile_observation(self) -> np.ndarray:
        """由当前 terrain_profile FLS 回波反推出地形相对高度剖面。"""
        if self.fls is None:
            return np.array([], dtype=np.float32)
        if self._sonar_ranges is None:
            return np.zeros(self.fls.n_beams, dtype=np.float32)

        profile = self.fls.get_terrain_profile_from_ranges(
            self._sonar_ranges,
            self.vehicle.position,
            self.vehicle.attitude,
        )
        return np.nan_to_num(profile, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在第一个航点附近随机化位置和朝向。"""
        state = np.zeros(12)
        waypoints = self.waypoints

        base_pos = waypoints[0].copy()
        base_pos[0] += self.np_random.uniform(-3.0, 3.0)
        base_pos[1] += self.np_random.uniform(-3.0, 3.0)
        base_pos[2] += self.np_random.uniform(-1.5, 1.5)
        state[0:3] = base_pos

        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            state[5] = np.arctan2(delta[1], delta[0]) + self.np_random.uniform(
                -np.pi / 4, np.pi / 4
            )
        else:
            state[5] = self.np_random.uniform(-np.pi, np.pi)

        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """生成贴地路径和障碍物。"""
        waypoints = generate_terrain_following_waypoints(
            self.np_random,
            terrain=self.terrain,
            n_waypoints=self._n_waypoints,
            spread=self.path_length,
            clearance_range=self._clearance_range,
            y_amplitude=self.task_config.y_amplitude,
            randomness=self.task_config.randomness,
            current=self.current,
        )
        self.path = QPMI(waypoints)
        self.waypoints = waypoints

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
            self.dvl.reset(seed=self._get_component_seed("dvl"))
        self._sonar_ranges = None

        return {
            "task_name": self.task_name,
            "n_waypoints": self._n_waypoints,
            "path_length": self.path.length,
            "target_clearance": self._target_clearance,
        }

    def _on_reset_complete(self) -> None:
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

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """执行地形跟踪任务步骤。"""
        tracker_result = self.tracker.update(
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
        progress = self.tracker.progress
        clearance = self._compute_clearance()

        waypoint_info = {
            "current_waypoint_index": self.tracker.waypoint_index,
            "n_waypoints": self.tracker.n_waypoints,
            "all_reached": self.tracker.all_waypoints_reached,
            "goal_distance": self.tracker.get_distance_to_goal(self.vehicle.position),
        }

        return progress, {
            "waypoints": waypoint_info,
            "tracker": tracker_result,
            "clearance": clearance,
            "target_clearance": self._target_clearance,
            "cross_track_error": self.tracker.cross_track_error,
            "clearance_error": abs(clearance - self._target_clearance),
            "path_length": self.path.length,
        }

    def _compute_clearance(self) -> float:
        """计算当前与海底的距离。"""
        if self.terrain is None:
            return self._target_clearance
        x, y, z = self.vehicle.position
        return z - self.terrain.get_seafloor_z(x, y)

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        waypoint_info = task_step_info["waypoints"]
        clearance = task_step_info["clearance"]

        return {
            "progress": progress,
            "path_length": self.path.length,
            "cross_track_error": self.tracker.cross_track_error,
            "heading_error": self.tracker.heading_error,
            "pitch_error": self.tracker.pitch_error,
            "chi_error": self.tracker.heading_error,
            "upsilon_error": self.tracker.pitch_error,
            "reached_goal": waypoint_info.get("all_reached", False),
            "goal_distance": waypoint_info.get("goal_distance", 0.0),
            "clearance": clearance,
            "target_clearance": self._target_clearance,
            "clearance_error": abs(clearance - self._target_clearance),
            "clearance_within_target_band": self._is_clearance_within_target_band(clearance),
        }

    def _build_task_observation(self) -> list:
        chi_error = self.tracker.heading_error
        upsilon_error = self.tracker.pitch_error
        clearance = self._compute_clearance()
        clearance_error = clearance - self._target_clearance
        return [
            build_heading_errors(chi_error, upsilon_error),
            np.array([clearance_error], dtype=np.float32),
            np.array([clearance], dtype=np.float32),
        ]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励 v2（含航点通过奖励）。"""
        if self.tracker.waypoint_just_passed:
            state_dict["waypoint_just_passed"] = True
            state_dict["waypoint_index"] = self.tracker._prev_waypoint_index
            state_dict["total_waypoints"] = self.tracker.n_waypoints
        else:
            state_dict["waypoint_just_passed"] = False

        components = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor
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

    def _get_task_reference_length(self) -> float:
        return self.path.length if self.path is not None else 0.0

    def _terminal_goal_condition_met(self, state_dict: Dict[str, Any]) -> bool:
        """是否已触发终端目标判定。"""
        if state_dict.get("reached_goal", False):
            return True
        goal_distance = state_dict.get("goal_distance", float("inf"))
        return goal_distance < self._goal_threshold

    def _is_clearance_within_target_band(self, clearance: float) -> bool:
        """终端 success 需要当前 clearance 落在任务目标带内。"""
        min_clearance, max_clearance = self._clearance_range
        return min_clearance <= clearance <= max_clearance

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """检查是否成功完成任务：到达终点且终端 clearance 合格。"""
        if self._terminal_goal_condition_met(state_dict) and state_dict.get(
            "clearance_within_target_band", False
        ):
            self.termination_tracker.set_success(
                progress=state_dict.get("progress", 0),
                path_length=state_dict.get("path_length", 0),
                goal_distance=state_dict.get("goal_distance", 0),
                clearance=state_dict.get("clearance", 0),
                clearance_range=list(self._clearance_range),
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """路径偏离 / 航向异常 / 碰撞 / 步数用尽 / 姿态超限。"""
        if self._terminal_goal_condition_met(state_dict) and not state_dict.get(
            "clearance_within_target_band", False
        ):
            self.termination_tracker.set_truncated(
                TerminationReason.ALTITUDE_EXCEEDED,
                goal_distance=state_dict.get("goal_distance", 0.0),
                clearance=state_dict.get("clearance", 0.0),
                clearance_range=list(self._clearance_range),
                target_clearance=state_dict.get("target_clearance", self._target_clearance),
            )
            return True

        if self.termination_tracker.check_path_deviation(
            state_dict,
            max_cross_track_error=self._max_cross_track_error,
        ):
            return True

        heading_error = abs(state_dict.get("heading_error", 0.0))
        if self.step_count > 200 and heading_error > np.pi * 0.75:
            self.termination_tracker.set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error),
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> "TerminationReason":
        return self.termination_tracker.reason

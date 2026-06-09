"""地形跟踪环境。

主实现采用已验证可训练的 v2 设计：
- 路径进度只基于 XY 路线，不让垂向误差污染 progress。
- 目标 z 由 ``terrain(x, y) + target_clearance`` 派生。
- 成功条件要求终点、终端 clearance 和整段 clearance band 占有率同时达标。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ..components.generation import generate_terrain_following_xy_waypoints
from ..components.navigation import TerrainProgressTracker, TerrainRouteProfile
from ..components.observation import ObsBounds
from .rewards import TerrainFollowingReward


class TerrainFollowingEnv(BaseAUVEnv):
    """物理一致的地形跟踪任务环境。"""

    task_name = "terrain_following"

    MAX_CLEARANCE_NORM = 100.0

    def __init__(self, *args, **kwargs):
        self._clearance_samples = 0
        self._clearance_band_steps = 0
        self._min_episode_clearance = float("inf")
        self._route_feasibility: Dict[str, float] = {}
        super().__init__(*args, **kwargs)

        self._max_cross_track_error = self.task_config.max_cross_track_error
        self._goal_threshold = self.task_config.goal_threshold
        self._acceptance_radius = self.task_config.waypoint_acceptance

        self.path_length = self.task_config.path.spread
        self._clearance_range = self.task_config.clearance_range
        self._target_clearance = float(np.mean(self._clearance_range))
        self._n_waypoints = self.task_config.path.n_waypoints

        self.path: Optional[TerrainRouteProfile] = None
        self.waypoints = None
        self.tracker: Optional[TerrainProgressTracker] = None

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

        pi = float(np.pi)
        max_clearance = self.MAX_CLEARANCE_NORM
        task_bounds = ObsBounds(
            low=np.array([-pi, -pi, -max_clearance, -max_clearance], dtype=np.float32),
            high=np.array([pi, pi, max_clearance, max_clearance], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

    def _component_bounds(self, component: str) -> ObsBounds:
        """terrain_profile FLS 输出归一化相对高度，而不是原始 range。"""
        if component == "fls" and self.fls is not None:
            return ObsBounds(
                low=np.full(self.fls.n_beams, -1.0, dtype=np.float32),
                high=np.full(self.fls.n_beams, 1.0, dtype=np.float32),
            )
        return super()._component_bounds(component)

    def _build_component_observation(self, component: str) -> np.ndarray:
        """地形跟踪中将 FLS range 转为相对地形剖面。"""
        if component == "fls":
            return self._build_fls_terrain_profile_observation()
        return super()._build_component_observation(component)

    def _build_fls_terrain_profile_observation(self) -> np.ndarray:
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

    def _task_reset(self) -> Dict[str, Any]:
        """生成水平路线，并构建地形派生目标包络。"""
        self._clearance_samples = 0
        self._clearance_band_steps = 0
        self._min_episode_clearance = float("inf")

        attempts = max(1, int(getattr(self.task_config, "route_generation_attempts", 8)))
        max_ref_pitch = float(getattr(self.task_config, "max_reference_pitch", 0.75))
        n_samples = int(getattr(self.task_config, "route_feasibility_samples", 200))
        surface_margin = float(getattr(self.task_config, "surface_margin", 2.0))

        best_route = None
        best_summary = None
        best_score = float("inf")

        for _ in range(attempts):
            xy_waypoints = generate_terrain_following_xy_waypoints(
                self.np_random,
                terrain=self.terrain,
                n_waypoints=self._n_waypoints,
                spread=self.path_length,
                y_amplitude=self.task_config.y_amplitude,
                randomness=self.task_config.randomness,
                current=self.current,
            )
            route = TerrainRouteProfile(
                xy_waypoints,
                self.terrain,
                self._target_clearance,
                clearance_range=tuple(self._clearance_range),
                surface_margin=surface_margin,
            )
            summary = route.feasibility_summary(n_samples=n_samples)
            lower, _ = sorted(self._clearance_range)
            score = (
                summary["out_of_band_fraction"] * 100.0
                + max(0.0, lower - summary["min_target_clearance"])
                + max(0.0, summary["max_abs_pitch"] - max_ref_pitch)
            )
            if score < best_score:
                best_route = route
                best_summary = summary
                best_score = score
            if score <= 1e-9:
                break

        self.path = best_route
        self.waypoints = self.path.waypoints
        self._route_feasibility = dict(best_summary or {})
        self._route_feasibility["feasible"] = bool(best_score <= 1e-9)
        self._route_feasibility["score"] = float(best_score)

        self.tracker = TerrainProgressTracker(
            route=self.path,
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
            "n_waypoints": self._n_waypoints,
            "path_length": self.path.length,
            "reference_length": self.path.length,
            "target_clearance": self._target_clearance,
            "route_feasibility": self._route_feasibility,
        }

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在目标包络起点附近出生。"""
        state = np.zeros(12)
        base_pos = self.path(0.0)
        base_pos[0] += self.np_random.uniform(-3.0, 3.0)
        base_pos[1] += self.np_random.uniform(-3.0, 3.0)
        base_pos[2] += self.np_random.uniform(-1.0, 1.0)
        state[0:3] = base_pos
        state[5] = self.path.heading_at(0.0) + self.np_random.uniform(-np.pi / 4, np.pi / 4)
        state[6] = 0.5
        return state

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

    def _compute_clearance(self) -> float:
        """使用 Terrain API 计算真实物理 clearance。"""
        if self.terrain is None:
            return self._target_clearance
        x, y, z = self.vehicle.position
        if hasattr(self.terrain, "get_clearance"):
            return float(self.terrain.get_clearance(x, y, z))
        return float(z - self.terrain.get_seafloor_z(x, y))

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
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
        target_clearance = self.path.target_clearance_at(progress)
        clearance = self._compute_clearance()
        clearance_error = clearance - target_clearance
        in_band = self._is_clearance_within_target_band(clearance)

        self._clearance_samples += 1
        self._clearance_band_steps += int(in_band)
        self._min_episode_clearance = min(self._min_episode_clearance, clearance)

        waypoint_info = {
            "current_waypoint_index": self.tracker.waypoint_index,
            "n_waypoints": self.tracker.n_waypoints,
            "all_reached": self.tracker.all_waypoints_reached,
            "goal_distance": self.tracker.get_distance_to_goal(self.vehicle.position),
        }
        # heading_error/pitch_error 保留原始 rad，供 info、termination 和观测使用；
        # chi_error/upsilon_error 是 reward 字段，按 PathFollowingEnv 契约归一化到 [-1, 1]。
        chi_error = float(np.clip(self.tracker.heading_error / np.pi, -1.0, 1.0))
        upsilon_error = float(np.clip(self.tracker.pitch_error / np.pi, -1.0, 1.0))

        return {
            "progress": progress,
            "progress_ratio": self._progress_ratio(progress),
            "path_length": self.path.length,
            "cross_track_error": self.tracker.cross_track_error,
            "heading_error": self.tracker.heading_error,
            "pitch_error": self.tracker.pitch_error,
            "chi_error": chi_error,
            "upsilon_error": upsilon_error,
            "reached_goal": waypoint_info.get("all_reached", False),
            "goal_distance": waypoint_info.get("goal_distance", 0.0),
            "clearance": clearance,
            "target_clearance": target_clearance,
            "clearance_error": clearance_error,
            "abs_clearance_error": abs(clearance_error),
            "clearance_within_target_band": in_band,
            "clearance_band_occupancy": self._clearance_band_occupancy(),
            "min_episode_clearance": self._min_episode_clearance,
            "waypoints": waypoint_info,
            "tracker": tracker_result,
            "route_feasibility": self._route_feasibility,
        }

    def _build_task_observation(self) -> list:
        # 观测仍使用 raw rad，和 observation_space 的 [-pi, pi] 边界一致。
        chi_error = self.tracker.heading_error
        upsilon_error = self.tracker.pitch_error
        clearance = self._compute_clearance()
        target_clearance = self.path.target_clearance_at(self.tracker.progress)
        clearance_error = clearance - target_clearance
        return [
            np.array([chi_error, upsilon_error], dtype=np.float32),
            np.array([clearance_error], dtype=np.float32),
            np.array([clearance], dtype=np.float32),
        ]

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励。"""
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

    def _terminal_goal_condition_met(self, state_dict: Dict[str, Any]) -> bool:
        progress_ratio = state_dict.get("progress_ratio", self._progress_ratio())
        if progress_ratio >= float(getattr(self.task_config, "success_progress_ratio", 0.98)):
            return True
        goal_distance = state_dict.get("goal_distance", float("inf"))
        return goal_distance < self._goal_threshold

    def _is_clearance_within_target_band(self, clearance: float) -> bool:
        lower, upper = sorted(self._clearance_range)
        return lower <= clearance <= upper

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功要求终点、终端 clearance 和整段 band occupancy 同时达标。"""
        if not self._terminal_goal_condition_met(state_dict):
            return False

        min_occupancy = float(getattr(self.task_config, "min_clearance_band_occupancy", 0.85))
        occupancy = state_dict.get("clearance_band_occupancy", 0.0)
        if state_dict.get("clearance_within_target_band", False) and occupancy >= min_occupancy:
            self.termination_tracker.set_success(
                progress=state_dict.get("progress", 0),
                progress_ratio=state_dict.get("progress_ratio", 0.0),
                path_length=state_dict.get("path_length", 0),
                goal_distance=state_dict.get("goal_distance", 0),
                clearance=state_dict.get("clearance", 0),
                clearance_band_occupancy=occupancy,
                clearance_range=list(self._clearance_range),
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """v2 使用 relaxed truncation：不按低累计 reward 早停。"""
        if self.termination_tracker.is_terminated:
            return False

        critical = float(getattr(self.task_config, "critical_clearance", 1.0))
        if state_dict.get("clearance", float("inf")) < critical:
            self.termination_tracker.set_truncated(
                TerminationReason.ALTITUDE_EXCEEDED,
                clearance=state_dict.get("clearance", 0.0),
                critical_clearance=critical,
            )
            return True

        if self._terminal_goal_condition_met(state_dict):
            min_occupancy = float(getattr(self.task_config, "min_clearance_band_occupancy", 0.85))
            self.termination_tracker.set_truncated(
                TerminationReason.ALTITUDE_EXCEEDED,
                goal_distance=state_dict.get("goal_distance", 0.0),
                clearance=state_dict.get("clearance", 0.0),
                clearance_band_occupancy=state_dict.get("clearance_band_occupancy", 0.0),
                min_clearance_band_occupancy=min_occupancy,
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

        return self._check_base_truncation_without_low_reward(state_dict)

    def _check_base_truncation_without_low_reward(self, state_dict: Dict[str, Any]) -> bool:
        tracker = self.termination_tracker
        if tracker.is_truncated:
            return True
        if tracker.check_collision(state_dict):
            return True
        if tracker.check_step_limit(self.step_count, self.max_steps):
            return True
        return tracker.check_attitude(
            abs(self.vehicle.roll),
            abs(self.vehicle.pitch),
            self.max_roll,
            self.max_pitch,
        )

    def _clearance_band_occupancy(self) -> float:
        if self._clearance_samples <= 0:
            return 0.0
        return float(self._clearance_band_steps / self._clearance_samples)

    def _progress_ratio(self, progress: Optional[float] = None) -> float:
        if self.path is None or self.path.length <= 1e-9:
            return 0.0
        u = self.tracker.progress if progress is None else progress
        return float(np.clip(u / self.path.length, 0.0, 1.0))

    def get_termination_reason(self) -> "TerminationReason":
        return self.termination_tracker.reason

"""Terrain-following v2：XY 路线进度 + 地形派生 clearance 控制。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..components import TerminationReason
from ..components.generation import generate_terrain_following_xy_waypoints
from ..components.navigation import TerrainProgressTracker, TerrainRouteProfile
from .env import TerrainFollowingEnv


class TerrainFollowingV2Env(TerrainFollowingEnv):
    """物理一致的地形跟踪任务环境。

    与旧版差异：
    - 路径进度只使用 XY 路线，不让垂向误差污染 progress。
    - 目标 z 由 ``terrain(x, y) + target_clearance`` 派生，不再使用任意 3D 插值曲线。
    - 成功条件要求整段 episode 的 clearance band 占有率达标。
    """

    task_name = "terrain_following_v2"
    MAX_CLEARANCE_NORM = 100.0

    def __init__(self, *args, **kwargs):
        self._clearance_samples = 0
        self._clearance_band_steps = 0
        self._min_episode_clearance = float("inf")
        self._route_feasibility: Dict[str, float] = {}
        super().__init__(*args, **kwargs)

    def _task_reset(self) -> Dict[str, Any]:
        """生成 v2 水平路线，并构建地形派生目标包络。"""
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
            self.dvl.reset(seed=self._get_component_seed("dvl"))
        self._sonar_ranges = None

        return {
            "task_name": self.task_name,
            "n_waypoints": self._n_waypoints,
            "path_length": self.path.length,
            "target_clearance": self._target_clearance,
            "route_feasibility": self._route_feasibility,
        }

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在 v2 目标包络起点附近出生。"""
        state = np.zeros(12)
        base_pos = self.path(0.0)
        base_pos[0] += self.np_random.uniform(-3.0, 3.0)
        base_pos[1] += self.np_random.uniform(-3.0, 3.0)
        base_pos[2] += self.np_random.uniform(-1.0, 1.0)
        state[0:3] = base_pos
        state[5] = self.path.heading_at(0.0) + self.np_random.uniform(-np.pi / 4, np.pi / 4)
        state[6] = 0.5
        return state

    def _compute_clearance(self) -> float:
        """使用 Terrain API 计算真实物理 clearance。"""
        if self.terrain is None:
            return self._target_clearance
        x, y, z = self.vehicle.position
        if hasattr(self.terrain, "get_clearance"):
            return float(self.terrain.get_clearance(x, y, z))
        return float(z - self.terrain.get_seafloor_z(x, y))

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """执行 v2 地形跟踪任务步骤。"""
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

        return progress, {
            "waypoints": waypoint_info,
            "tracker": tracker_result,
            "clearance": clearance,
            "target_clearance": target_clearance,
            "cross_track_error": self.tracker.cross_track_error,
            "clearance_error": clearance_error,
            "abs_clearance_error": abs(clearance_error),
            "clearance_band_occupancy": self._clearance_band_occupancy(),
            "min_episode_clearance": self._min_episode_clearance,
            "path_length": self.path.length,
            "progress_ratio": self._progress_ratio(progress),
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        waypoint_info = task_step_info["waypoints"]
        clearance = task_step_info["clearance"]
        target_clearance = task_step_info["target_clearance"]
        clearance_error = task_step_info["clearance_error"]

        return {
            "progress": progress,
            "progress_ratio": task_step_info["progress_ratio"],
            "path_length": self.path.length,
            "cross_track_error": self.tracker.cross_track_error,
            "heading_error": self.tracker.heading_error,
            "pitch_error": self.tracker.pitch_error,
            "chi_error": self.tracker.heading_error,
            "upsilon_error": self.tracker.pitch_error,
            "reached_goal": waypoint_info.get("all_reached", False),
            "goal_distance": waypoint_info.get("goal_distance", 0.0),
            "clearance": clearance,
            "target_clearance": target_clearance,
            "clearance_error": clearance_error,
            "abs_clearance_error": abs(clearance_error),
            "clearance_within_target_band": self._is_clearance_within_target_band(clearance),
            "clearance_band_occupancy": task_step_info["clearance_band_occupancy"],
            "min_episode_clearance": task_step_info["min_episode_clearance"],
            "route_feasibility": self._route_feasibility,
        }

    def _build_task_observation(self) -> list:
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

    def _terminal_goal_condition_met(self, state_dict: Dict[str, Any]) -> bool:
        progress_ratio = state_dict.get("progress_ratio", self._progress_ratio())
        if progress_ratio >= float(getattr(self.task_config, "success_progress_ratio", 0.98)):
            return True
        goal_distance = state_dict.get("goal_distance", float("inf"))
        return goal_distance < self._goal_threshold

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

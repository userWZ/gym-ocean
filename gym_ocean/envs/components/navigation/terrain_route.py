"""地形跟踪 v2 路线与 XY 进度跟踪器。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import fminbound

from ....utils import ssa


class TerrainRouteProfile:
    """水平路线 + 地形派生垂向目标。

    路线的弧长参数只由 XY 折线决定；目标 z 由当前位置海床高度和目标 clearance
    派生。这样可以避免把任意 3D 插值曲线误当成物理可行的海底跟踪真值。
    """

    def __init__(
        self,
        xy_waypoints: np.ndarray,
        terrain: Any,
        target_clearance: float,
        *,
        clearance_range: Tuple[float, float],
        surface_margin: float = 2.0,
    ):
        self.xy_waypoints = np.asarray(xy_waypoints, dtype=np.float64)
        if self.xy_waypoints.ndim != 2 or self.xy_waypoints.shape[1] != 2:
            raise ValueError("xy_waypoints 必须是形状为 (n, 2) 的数组")
        if len(self.xy_waypoints) < 2:
            raise ValueError("地形跟踪 v2 至少需要两个 XY 航点")

        self.terrain = terrain
        self.target_clearance = float(target_clearance)
        self.clearance_range = tuple(sorted(float(v) for v in clearance_range))
        self.surface_z = -float(surface_margin)

        deltas = np.diff(self.xy_waypoints, axis=0)
        self.segment_lengths = np.linalg.norm(deltas, axis=1)
        if np.any(self.segment_lengths < 1e-6):
            raise ValueError("地形跟踪 v2 XY 航点存在重复点或过短段")
        self.us = np.concatenate([[0.0], np.cumsum(self.segment_lengths)])
        self.length = float(self.us[-1])
        self.waypoints = self._build_reference_waypoints()

    def _build_reference_waypoints(self) -> np.ndarray:
        z = [self.target_z_at_xy(xy) for xy in self.xy_waypoints]
        return np.column_stack([self.xy_waypoints, np.asarray(z, dtype=np.float64)])

    def _segment_index(self, progress: float) -> int:
        u = float(np.clip(progress, 0.0, self.length))
        idx = int(np.searchsorted(self.us, u, side="right") - 1)
        return min(max(idx, 0), len(self.segment_lengths) - 1)

    def xy_at(self, progress: float) -> np.ndarray:
        """返回弧长 progress 对应的 XY 点。"""
        u = float(np.clip(progress, 0.0, self.length))
        idx = self._segment_index(u)
        local = (u - self.us[idx]) / self.segment_lengths[idx]
        return (
            self.xy_waypoints[idx]
            + local * (self.xy_waypoints[idx + 1] - self.xy_waypoints[idx])
        )

    def heading_at(self, progress: float) -> float:
        """返回当前 XY 段的航向角。"""
        idx = self._segment_index(progress)
        delta = self.xy_waypoints[idx + 1] - self.xy_waypoints[idx]
        return float(np.arctan2(delta[1], delta[0]))

    def target_clearance_at(self, progress: float) -> float:
        """返回当前路线进度的目标净空。当前版本使用常数目标。"""
        _ = progress
        return self.target_clearance

    def target_z_at_xy(self, xy: np.ndarray) -> float:
        """由地形和目标 clearance 派生目标 z，并保证不越过海面安全边界。"""
        x, y = float(xy[0]), float(xy[1])
        raw_z = self.terrain.get_seafloor_z(x, y) + self.target_clearance
        return float(min(raw_z, self.surface_z))

    def target_z_at(self, progress: float) -> float:
        return self.target_z_at_xy(self.xy_at(progress))

    def pitch_at(self, progress: float, delta: float = 1.0) -> float:
        """用有限差分估计目标 clearance 包络的俯仰角。"""
        if self.length <= 1e-6:
            return 0.0
        u0 = max(0.0, float(progress) - delta)
        u1 = min(self.length, float(progress) + delta)
        if u1 - u0 < 1e-6:
            return 0.0
        dz = self.target_z_at(u1) - self.target_z_at(u0)
        return float(np.arctan2(-dz, u1 - u0))

    def get_direction_angles(self, progress: float) -> Tuple[float, float]:
        return self.heading_at(progress), self.pitch_at(progress)

    def __call__(self, progress: float) -> np.ndarray:
        xy = self.xy_at(progress)
        return np.array([xy[0], xy[1], self.target_z_at_xy(xy)], dtype=np.float64)

    def clearance_at_position(self, position: np.ndarray) -> float:
        x, y, z = np.asarray(position, dtype=np.float64)
        if hasattr(self.terrain, "get_clearance"):
            return float(self.terrain.get_clearance(x, y, z))
        return float(z - self.terrain.get_seafloor_z(x, y))

    def feasibility_summary(self, n_samples: int = 200) -> Dict[str, float]:
        """采样检查目标包络是否物理可行。"""
        us = np.linspace(0.0, self.length, max(2, int(n_samples)))
        points = np.array([self(u) for u in us])
        seafloor = self.terrain.get_seafloor_z(points[:, 0], points[:, 1])
        clearance = points[:, 2] - seafloor
        lower, upper = self.clearance_range
        pitches = np.array([abs(self.pitch_at(u)) for u in us])
        return {
            "length": self.length,
            "min_target_clearance": float(np.min(clearance)),
            "max_target_clearance": float(np.max(clearance)),
            "out_of_band_fraction": float(np.mean((clearance < lower) | (clearance > upper))),
            "max_abs_pitch": float(np.max(pitches)),
        }


class TerrainProgressTracker:
    """基于 XY 投影的地形跟踪进度与制导误差跟踪器。"""

    def __init__(
        self,
        route: TerrainRouteProfile,
        lookahead_distance: float = 10.0,
        cruise_speed: float = 1.5,
        enable_speed_control: bool = True,
        search_ahead: float = 20.0,
        search_behind: float = 2.0,
    ):
        self.path = route
        self.lookahead_distance = lookahead_distance
        self.cruise_speed = cruise_speed
        self.enable_speed_control = enable_speed_control
        self.search_ahead = search_ahead
        self.search_behind = search_behind

        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.clearance_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        self.speed_error = 0.0
        self.waypoint_index = 0
        self._prev_waypoint_index = 0

    def reset(self, route: Optional[TerrainRouteProfile] = None) -> None:
        if route is not None:
            self.path = route
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.clearance_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        self.speed_error = 0.0
        self.waypoint_index = 0
        self._prev_waypoint_index = 0

    def update(
        self,
        vehicle_position: np.ndarray,
        vehicle_velocity: Optional[np.ndarray],
        vehicle_attitude: np.ndarray,
    ) -> Dict[str, float]:
        raw_progress = self._find_closest_progress_xy(vehicle_position)
        self.progress = max(self.progress, raw_progress)

        path_heading = self.path.heading_at(self.progress)
        path_pitch = self.path.pitch_at(self.progress)
        self.cross_track_error = self._compute_cross_track_error(
            vehicle_position, self.path.xy_at(self.progress), path_heading
        )

        clearance = self.path.clearance_at_position(vehicle_position)
        target_clearance = self.path.target_clearance_at(self.progress)
        self.clearance_error = clearance - target_clearance
        self.altitude_error = self.clearance_error

        desired_heading, desired_pitch = self._compute_guidance(
            path_heading, path_pitch, self.cross_track_error, self.clearance_error
        )
        self.heading_error = ssa(vehicle_attitude[2] - desired_heading)
        self.pitch_error = ssa(vehicle_attitude[1] - desired_pitch)

        if self.enable_speed_control and vehicle_velocity is not None:
            self.speed_error = self.cruise_speed - vehicle_velocity[0]
        else:
            self.speed_error = 0.0

        self._prev_waypoint_index = self.waypoint_index
        self.waypoint_index = self._derive_waypoint_index()
        return self._build_result(path_heading, path_pitch, desired_heading, desired_pitch)

    def _find_closest_progress_xy(self, position: np.ndarray) -> float:
        u_min = max(0.0, self.progress - self.search_behind)
        u_max = min(self.path.length, self.progress + self.search_ahead)
        if u_max - u_min < 1e-9:
            return self.progress
        xy = np.asarray(position[:2], dtype=np.float64)
        result = fminbound(
            lambda u: np.sum((self.path.xy_at(u) - xy) ** 2),
            u_min,
            u_max,
            xtol=1e-6,
            maxfun=500,
        )
        return float(result)

    @staticmethod
    def _compute_cross_track_error(
        vehicle_position: np.ndarray,
        path_xy: np.ndarray,
        path_heading: float,
    ) -> float:
        delta = np.asarray(vehicle_position[:2], dtype=np.float64) - path_xy
        return float(-np.sin(path_heading) * delta[0] + np.cos(path_heading) * delta[1])

    def _compute_guidance(
        self,
        path_heading: float,
        path_pitch: float,
        cross_track_error: float,
        clearance_error: float,
    ) -> Tuple[float, float]:
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = path_heading + chi_correction

        lateral_dist = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        pitch_correction = np.arctan2(clearance_error, lateral_dist)
        desired_pitch = path_pitch + pitch_correction
        return desired_heading, desired_pitch

    def _derive_waypoint_index(self) -> int:
        idx = 0
        for i, u in enumerate(self.path.us):
            if self.progress >= u - 1.0:
                idx = i
            else:
                break
        return idx

    @property
    def waypoint_just_passed(self) -> bool:
        return self.waypoint_index > self._prev_waypoint_index

    @property
    def n_waypoints(self) -> int:
        return len(self.path.waypoints)

    @property
    def all_waypoints_reached(self) -> bool:
        return self.waypoint_index >= self.n_waypoints - 1

    def get_distance_to_goal(self, vehicle_position: np.ndarray) -> float:
        final_xy = self.path.xy_waypoints[-1]
        return float(np.linalg.norm(np.asarray(vehicle_position[:2]) - final_xy))

    def get_errors(self) -> Dict[str, float]:
        result = {
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "clearance_error": self.clearance_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
        }
        if self.enable_speed_control:
            result["speed_error"] = self.speed_error
        return result

    def _build_result(
        self,
        path_heading: float,
        path_pitch: float,
        desired_heading: float,
        desired_pitch: float,
    ) -> Dict[str, float]:
        result = {
            "progress": self.progress,
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "clearance_error": self.clearance_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
            "desired_heading": desired_heading,
            "desired_pitch": desired_pitch,
            "path_heading": path_heading,
            "path_pitch": path_pitch,
            "waypoint_index": self.waypoint_index,
            "waypoint_just_passed": self.waypoint_just_passed,
        }
        if self.enable_speed_control:
            result["speed_error"] = self.speed_error
        return result

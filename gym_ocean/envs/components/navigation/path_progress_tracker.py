"""
PathProgressTracker — 路径进度追踪器。

单一事实来源：将 progress（弧长参数）作为唯一核心状态，
航点通过、跟踪误差、制导指令全部由 progress 派生。

合并了原 WaypointManager + PathFollower + QPMI.get_closest_u 的职责，
消除了三者之间的循环依赖。

设计要点：
- progress 单调递增（AUV 只向前推进），天然防止 S 形路径跳段
- 搜索范围基于物理（上一步 progress ± margin），不依赖离散 wp_idx
- 航点通过判定 = progress >= us[i]，无额外状态

使用边界：
- search_ahead/search_behind 应覆盖单步最大位移加少量噪声；太小会投影失败，
  太大可能在自交/回环路径上跳到错误段。
- progress 是弧长参数，不是 [0,1] 归一化比例；需要比例时使用 progress/path.length。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import fminbound

from ....utils import ssa, Rzyx


class PathProgressTracker:
    """
    路径进度追踪器。

    职责：
    1. 追踪 AUV 在路径上的 progress（弧长参数，单调递增）
    2. 计算跟踪误差（cross_track, heading, pitch）
    3. 计算 Lookahead 制导指令
    4. 派生航点通过状态
    5. 巡航速度控制

    用法：
        tracker = PathProgressTracker(path, lookahead_distance=10.0)
        tracker.update(vehicle_position, vehicle_velocity, vehicle_attitude)
        # 读取 tracker.progress, tracker.heading_error, tracker.waypoint_index, ...
    """

    def __init__(
        self,
        path: Any,
        lookahead_distance: float = 10.0,
        cruise_speed: float = 1.5,
        enable_speed_control: bool = True,
        search_ahead: float = 20.0,
        search_behind: float = 2.0,
        adaptive_lookahead: bool = True,
        max_correction_rad: float = 1.0,
    ):
        """
        Args:
            path: QPMI 路径对象，需支持 __call__(u), get_direction_angles(u), us, length
            lookahead_distance: 基础 Lookahead 距离 (m)
            cruise_speed: 巡航速度 (m/s)
            enable_speed_control: 是否启用巡航速度控制
            search_ahead: 每步最大前向搜索距离 (m)，应 > max_speed * dt * 几倍
            search_behind: 每步最大后向搜索距离 (m)，容忍噪声/小幅后退
            adaptive_lookahead: 是否启用自适应 lookahead。开启后实际 lookahead =
                max(lookahead_distance, 2 * |cross_track_error|)，避免制导饱和。
            max_correction_rad: 制导修正角的最大幅度 (rad)。默认 1.0 rad ≈ 57°，
                防止初始大误差时 desired_heading 跳变过大撕裂航向控制。
        """
        self.path = path
        self.lookahead_distance = lookahead_distance
        self.cruise_speed = cruise_speed
        self.enable_speed_control = enable_speed_control
        self.search_ahead = search_ahead
        self.search_behind = search_behind
        self.adaptive_lookahead = adaptive_lookahead
        self.max_correction_rad = float(max_correction_rad)

        # 核心状态
        self.progress: float = 0.0

        # 派生状态（每次 update 后刷新）
        self.cross_track_error: float = 0.0
        self.altitude_error: float = 0.0
        self.heading_error: float = 0.0
        self.pitch_error: float = 0.0
        self.speed_error: float = 0.0
        self.waypoint_index: int = 0
        self._prev_waypoint_index: int = 0

    def reset(self, path: Optional[Any] = None) -> None:
        """重置追踪器。可选传入新路径。"""
        if path is not None:
            self.path = path
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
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
        """
        核心更新：根据 AUV 当前状态刷新所有追踪量。

        Args:
            vehicle_position: [x, y, z]
            vehicle_velocity: [u, v, w] body frame (speed control 需要)
            vehicle_attitude: [roll, pitch, yaw]

        Returns:
            包含所有跟踪状态的字典
        """
        # --- 1. 搜索最近投影点（基于上一步 progress 的局部窗口） ---
        raw_progress = self._find_closest_progress(vehicle_position)
        # 单调约束：progress 只增不减。这样即使 AUV 短暂倒退或路径自交，
        # 也不会把任务进度倒回上一段。
        self.progress = max(self.progress, raw_progress)

        # --- 2. 路径几何查询 ---
        path_position = self.path(self.progress)
        chi_path, upsilon_path = self.path.get_direction_angles(self.progress)

        # --- 3. 横向 / 高度误差（Serret-Frenet 坐标系） ---
        self.cross_track_error, self.altitude_error = self._compute_position_errors(
            vehicle_position, path_position, chi_path, upsilon_path
        )

        # --- 4. Lookahead 制导 ---
        desired_heading, desired_pitch = self._compute_guidance(
            chi_path, upsilon_path, self.cross_track_error, self.altitude_error
        )
        vehicle_yaw = vehicle_attitude[2]
        vehicle_pitch = vehicle_attitude[1]
        self.heading_error = ssa(vehicle_yaw - desired_heading)
        self.pitch_error = ssa(vehicle_pitch - desired_pitch)

        # --- 5. 巡航速度控制：保留原始速度误差 (m/s) ---
        if self.enable_speed_control and vehicle_velocity is not None:
            self.speed_error = self.cruise_speed - vehicle_velocity[0]
        else:
            self.speed_error = 0.0

        # --- 6. 航点通过（纯派生，不是独立状态） ---
        self._prev_waypoint_index = self.waypoint_index
        self.waypoint_index = self._derive_waypoint_index()

        return self._build_result(chi_path, upsilon_path, desired_heading, desired_pitch)

    # ----------------------------------------------------------------
    # 搜索
    # ----------------------------------------------------------------

    def _find_closest_progress(self, position: np.ndarray) -> float:
        """在 [progress - behind, progress + ahead] 范围内搜索最近投影。"""
        u_min = max(0.0, self.progress - self.search_behind)
        u_max = min(self.path.length, self.progress + self.search_ahead)

        if u_max - u_min < 1e-9:
            return self.progress

        pos = np.asarray(position)
        # fminbound 在局部窗口内最小化欧氏距离平方。局部搜索比全局搜索更稳定，
        # 尤其是 S 形/回环路径，能避免跨段投影。
        result = fminbound(
            lambda u: np.sum((self.path(u) - pos) ** 2), u_min, u_max, xtol=1e-6, maxfun=500
        )
        return float(result)

    # ----------------------------------------------------------------
    # 航点
    # ----------------------------------------------------------------

    def _derive_waypoint_index(self) -> int:
        """从 progress 推导当前航点索引：第一个 us[i] > progress 的前一个。"""
        us = self.path.us
        idx = 0
        for i in range(len(us)):
            # 1m 容差让“接近航点”即可视为通过，避免数值优化投影永远差一点。
            if self.progress >= us[i] - 1.0:
                idx = i
            else:
                break
        return idx

    @property
    def waypoint_just_passed(self) -> bool:
        """本次 update 是否刚通过了一个航点。"""
        return self.waypoint_index > self._prev_waypoint_index

    @property
    def n_waypoints(self) -> int:
        return len(self.path.waypoints)

    @property
    def all_waypoints_reached(self) -> bool:
        return self.waypoint_index >= self.n_waypoints - 1

    def get_distance_to_goal(self, vehicle_position: np.ndarray) -> float:
        """到最后一个航点的直线距离。"""
        final = self.path.waypoints[-1]
        return float(np.linalg.norm(vehicle_position - final))

    # ----------------------------------------------------------------
    # 跟踪误差 & 制导（与原 PathFollower 一致的算法）
    # ----------------------------------------------------------------

    @staticmethod
    def _compute_position_errors(
        vehicle_position: np.ndarray,
        path_position: np.ndarray,
        path_heading: float,
        path_pitch: float,
    ) -> Tuple[float, float]:
        """Serret-Frenet 坐标系下的横向误差和高度误差。"""
        position_error = vehicle_position - path_position
        # R_path 把路径切向朝向转成局部坐标系；y/z 分量分别代表横向和高度误差。
        R_path = Rzyx(0, path_pitch, path_heading)
        error_sf = R_path.T @ position_error
        return float(error_sf[1]), float(error_sf[2])

    def _compute_guidance(
        self,
        path_heading: float,
        path_pitch: float,
        cross_track_error: float,
        altitude_error: float,
    ) -> Tuple[float, float]:
        """Lookahead 制导律（自适应 + 修正角饱和保护）。

        关键改进:
        - **自适应 lookahead**: 当 |CTE| > 0.5 * base_lookahead 时按比例扩大，
          防止 arctan2 饱和到 ±π/2（饱和会导致 desired_heading 与车体当前
          航向相差近 90°，任何控制器都无法稳定恢复）。
        - **修正角饱和**: 制导修正角裁剪到 ±max_correction_rad，避免初始大
          误差时 desired_heading 跳变过大撕裂航向控制。
        """
        # 自适应 lookahead：误差越大，lookahead 越远，避免饱和
        base_la = max(self.lookahead_distance, 1e-3)
        if self.adaptive_lookahead:
            la_horizontal = max(base_la, 2.0 * abs(cross_track_error))
            la_vertical = max(base_la, 2.0 * abs(altitude_error))
        else:
            la_horizontal = base_la
            la_vertical = base_la

        # 横向制导
        chi_correction = np.arctan2(-cross_track_error, la_horizontal)
        chi_correction = float(np.clip(
            chi_correction, -self.max_correction_rad, self.max_correction_rad
        ))
        desired_heading = path_heading + chi_correction

        # 高度制导
        lateral_dist = np.sqrt(cross_track_error**2 + la_vertical**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_dist)
        upsilon_correction = float(np.clip(
            upsilon_correction, -self.max_correction_rad, self.max_correction_rad
        ))
        desired_pitch = path_pitch + upsilon_correction

        return desired_heading, desired_pitch

    # ----------------------------------------------------------------
    # 输出
    # ----------------------------------------------------------------

    def get_errors(self) -> Dict[str, float]:
        """返回当前原始跟踪误差。"""
        result = {
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
        }
        if self.enable_speed_control:
            result["speed_error"] = self.speed_error
        return result

    def _build_result(
        self,
        chi_path: float,
        upsilon_path: float,
        desired_heading: float,
        desired_pitch: float,
    ) -> Dict[str, float]:
        # result 同时服务 reward、info 和调试图；保留 path_* 与 desired_*，
        # 方便区分“路径本身朝向”和“LOS 修正后的目标朝向”。
        result = {
            "progress": self.progress,
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
            "desired_heading": desired_heading,
            "desired_pitch": desired_pitch,
            "path_heading": chi_path,
            "path_pitch": upsilon_path,
            "waypoint_index": self.waypoint_index,
            "waypoint_just_passed": self.waypoint_just_passed,
        }
        if self.enable_speed_control:
            result["speed_error"] = self.speed_error
        return result

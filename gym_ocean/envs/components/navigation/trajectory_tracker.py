"""
轨迹跟踪 LOS 制导模块。

对标 PathFollower：
- PathFollower → 路径跟踪（弧长参数化 path(u)）
- TrajectoryTracker → 轨迹跟踪（时间参数化 trajectory(t)）

两者的 LOS 制导律完全相同：
1. Serret-Frenet 坐标系分解位置误差 → cross_track_error, altitude_error
2. LOS 制导律计算 desired_heading, desired_pitch
3. heading_error / pitch_error 是相对 LOS 修正方向（不是轨迹切线）
   —— 给 DRL agent 提供"应该往哪转才能回到轨迹上"的直接信号
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ....utils import ssa, Rzyx
from ..generation.trajectory_generator import Trajectory


class TrajectoryTracker:
    """
    轨迹跟踪 LOS 制导模块。

    工作流程（每步调用 update）：
    1. 查询 trajectory.position(t) 和 trajectory.get_direction_angles(t)
    2. 在 Serret-Frenet 路径坐标系下分解位置误差 → cross_track_error, altitude_error
    3. LOS 制导律计算 desired_heading, desired_pitch
    4. heading_error = ssa(vehicle_yaw - desired_heading)
    5. pitch_error = ssa(vehicle_pitch - desired_pitch)
    """

    def __init__(
        self,
        lookahead_distance: float = 10.0,
        cruise_speed: float = 1.5,
        enable_speed_control: bool = True,
    ):
        self.lookahead_distance = lookahead_distance
        self.cruise_speed = cruise_speed
        self.enable_speed_control = enable_speed_control

        self.cross_track_error: float = 0.0
        self.altitude_error: float = 0.0
        self.heading_error: float = 0.0
        self.pitch_error: float = 0.0
        self.speed_error: float = 0.0
        self.position_error: np.ndarray = np.zeros(3)
        self.velocity_error: np.ndarray = np.zeros(3)

    def reset(self) -> None:
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        self.speed_error = 0.0
        self.position_error = np.zeros(3)
        self.velocity_error = np.zeros(3)

    def update(
        self,
        t: float,
        vehicle_position: np.ndarray,
        vehicle_velocity_world: np.ndarray,
        vehicle_attitude: np.ndarray,
        trajectory: Trajectory,
    ) -> Dict[str, float]:
        """
        更新跟踪误差。

        Args:
            t: 当前仿真时间
            vehicle_position: 载具位置 [x, y, z]（世界系）
            vehicle_velocity_world: 载具速度 [vx, vy, vz]（世界系）
            vehicle_attitude: 载具姿态 [roll, pitch, yaw]
            trajectory: 轨迹对象

        Returns:
            误差字典
        """
        desired_pos = trajectory.position(t)
        desired_vel = trajectory.velocity(t)
        chi_traj, upsilon_traj = trajectory.get_direction_angles(t)

        self.position_error = vehicle_position - desired_pos
        self.velocity_error = vehicle_velocity_world - desired_vel

        cross_track, altitude = self._compute_position_errors(
            vehicle_position, desired_pos, chi_traj, upsilon_traj,
        )
        self.cross_track_error = cross_track
        self.altitude_error = altitude

        desired_heading, desired_pitch = self._compute_guidance(
            chi_traj, upsilon_traj, cross_track, altitude,
        )

        self.heading_error = ssa(vehicle_attitude[2] - desired_heading)
        self.pitch_error = ssa(vehicle_attitude[1] - desired_pitch)

        if self.enable_speed_control:
            forward_speed = np.linalg.norm(vehicle_velocity_world[:2])
            self.speed_error = np.clip(
                (self.cruise_speed - forward_speed) / max(self.cruise_speed, 1e-6), -1, 1,
            )

        return {
            'cross_track_error': self.cross_track_error,
            'altitude_error': self.altitude_error,
            'heading_error': self.heading_error,
            'pitch_error': self.pitch_error,
            'position_error': self.position_error.copy(),
            'velocity_error': self.velocity_error.copy(),
            'desired_heading': desired_heading,
            'desired_pitch': desired_pitch,
            'traj_heading': chi_traj,
            'traj_pitch': upsilon_traj,
        }

    def _compute_position_errors(
        self,
        vehicle_position: np.ndarray,
        traj_position: np.ndarray,
        traj_heading: float,
        traj_pitch: float,
    ) -> Tuple[float, float]:
        """在 Serret-Frenet 路径坐标系下分解位置误差。"""
        error_world = vehicle_position - traj_position
        R_path = Rzyx(0, traj_pitch, traj_heading)
        error_path_frame = R_path.T @ error_world

        cross_track = float(error_path_frame[1])
        altitude = float(error_path_frame[2])
        return cross_track, altitude

    def _compute_guidance(
        self,
        traj_heading: float,
        traj_pitch: float,
        cross_track_error: float,
        altitude_error: float,
    ) -> Tuple[float, float]:
        """LOS 制导律（与 PathFollower._compute_guidance 完全相同）。"""
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = traj_heading + chi_correction

        lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_distance)
        desired_pitch = traj_pitch + upsilon_correction

        return desired_heading, desired_pitch

    def get_normalized_errors(self, max_cross_track: float = 20.0) -> Dict[str, float]:
        """归一化误差，用于 RL 观测。"""
        return {
            'cross_track_error_norm': np.clip(self.cross_track_error / max_cross_track, -1, 1),
            'altitude_error_norm': np.clip(self.altitude_error / max_cross_track, -1, 1),
            'heading_error_norm': np.clip(self.heading_error / np.pi, -1, 1),
            'pitch_error_norm': np.clip(self.pitch_error / np.pi, -1, 1),
        }

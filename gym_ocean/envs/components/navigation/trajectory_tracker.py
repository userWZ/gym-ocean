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

与 PathProgressTracker 不同的是，这里没有“投影搜索”和“单调 progress”：
reference state 完全由当前时间 t 决定，因此 position_error/velocity_error 保留
世界系 3D 向量，供 reward 判断是否按时到达。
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

        # 时间轨迹要求同时匹配位置和速度；只贴近轨迹点但速度反向也应被惩罚。
        self.position_error = vehicle_position - desired_pos
        self.velocity_error = vehicle_velocity_world - desired_vel

        cross_track, altitude = self._compute_position_errors(
            vehicle_position,
            desired_pos,
            chi_traj,
            upsilon_traj,
        )
        self.cross_track_error = cross_track
        self.altitude_error = altitude

        desired_heading, desired_pitch = self._compute_guidance(
            chi_traj,
            upsilon_traj,
            cross_track,
            altitude,
        )

        self.heading_error = ssa(vehicle_attitude[2] - desired_heading)
        self.pitch_error = ssa(vehicle_attitude[1] - desired_pitch)

        if self.enable_speed_control:
            # 速度控制只看水平速度模长，避免 heave 速度干扰 cruise speed 误差。
            forward_speed = np.linalg.norm(vehicle_velocity_world[:2])
            self.speed_error = self.cruise_speed - forward_speed

        return {
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
            "position_error": self.position_error.copy(),
            "velocity_error": self.velocity_error.copy(),
            "desired_heading": desired_heading,
            "desired_pitch": desired_pitch,
            "traj_heading": chi_traj,
            "traj_pitch": upsilon_traj,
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
        # 轨迹切线方向定义局部坐标系，y/z 分量分别是横向和垂向偏差。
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
        # cross_track 为正时，期望航向向负方向修正；altitude_error 直接进入
        # pitch 修正，使 AUV 朝参考轨迹的垂向误差方向回归。
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = traj_heading + chi_correction

        lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_distance)
        desired_pitch = traj_pitch + upsilon_correction

        return desired_heading, desired_pitch

    def get_errors(self) -> Dict[str, float]:
        """返回当前原始跟踪误差。"""
        return {
            "cross_track_error": self.cross_track_error,
            "altitude_error": self.altitude_error,
            "heading_error": self.heading_error,
            "pitch_error": self.pitch_error,
            "speed_error": self.speed_error,
        }

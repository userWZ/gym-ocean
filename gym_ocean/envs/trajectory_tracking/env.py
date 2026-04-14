"""
轨迹跟踪环境 v2。

目标：跟踪时间参数化的 3D 轨迹 p_d(t)。
成功：在规定时间内到达轨迹终点。
失败：位置误差过大或碰撞。

核心特性：
- 使用 TrajectoryTracker（LOS 制导）计算误差
  heading_error / pitch_error 是相对 LOS 修正方向，
  不是相对轨迹切线——给 agent 提供"应该往哪转"的直接信号
- 独立的 trajectory_generator（解析参数方程）
- 精简观测空间（~24 维）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..base_env import BaseAUVEnv
from ..components.generation.trajectory_generator import Trajectory
from ..components.navigation.trajectory_tracker import TrajectoryTracker
from ..components.generation.trajectory_generator import generate_trajectory, TrajectoryConfig
from ..components.observation import (
    build_heading_errors,
    ObsBounds,
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
)
from ..components import TerminationReason
from .rewards import TrajectoryTrackingReward
from ...utils import ssa, Rzyx


class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境 v2。

    观测空间 (~24 维):
        - 载具状态 (9维): 线速度 + 姿态 + 角速度
        - 海流速度 (3维, 可选)
        - 位置误差 (3维): 归一化的 3D 误差向量
        - 速度误差 (3维): 归一化的 3D 速度误差
        - 航向/俯仰误差 (2维): 相对于 LOS 制导方向（不是轨迹切线）
        - 时间进度 (1维): t / T
        - 前方轨迹曲率 (2维): 当前和前方航向变化
        - 到终点距离 (1维): 归一化
    """

    task_name = 'trajectory_tracking'

    MAX_POS_ERROR_NORM = 20.0
    MAX_VEL_ERROR_NORM = 5.0
    LOOKAHEAD_DT = 5.0

    def __init__(self, trajectory: Optional[Trajectory] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)

        cfg = self._env_config
        tc = self._task_config
        self._max_position_error = tc.max_position_error
        self._trajectory_duration = tc.trajectory_duration
        self._cruise_speed = tc.cruise_speed

        self._trajectory: Optional[Trajectory] = None
        self._trajectory_samples: Optional[np.ndarray] = None
        self.tracker = TrajectoryTracker(
            lookahead_distance=tc.lookahead_distance,
            cruise_speed=tc.cruise_speed,
            enable_speed_control=True,
        )

        reward_configs = cfg.reward_configs
        self.reward_model = TrajectoryTrackingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            attitude_cfg=reward_configs.get('attitude', {}),
            max_position_error=self._max_position_error,
        )

        if tc.enable_fls:
            fls_cfg_data = tc.fls or {}
            if isinstance(fls_cfg_data, dict) and fls_cfg_data:
                self.fls = FLS(FLSConfig.from_dict(fls_cfg_data))
            else:
                self.fls = FLS(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None

        if tc.enable_dvl:
            dvl_raw = tc.dvl or {}
            self.dvl = DVL(DVLConfig.from_dict(dvl_raw))
        else:
            self.dvl = None

        _PI = float(np.pi)
        _PE = self.MAX_POS_ERROR_NORM  # 20.0
        _VE = self.MAX_VEL_ERROR_NORM  # 5.0
        task_bounds = ObsBounds(
            low=np.array(
                [
                    -_PE,
                    -_PE,
                    -_PE,  # position_error 3D (m)
                    -_VE,
                    -_VE,
                    -_VE,  # velocity_error 3D (m/s)
                    -_PI,
                    -_PI,  # heading/pitch error (rad)
                    0.0,  # time_progress [0,1]
                    -_PI,
                    -_PI,  # curvature (rad)
                    0.0,  # goal_distance (m)
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    _PE,
                    _PE,
                    _PE,
                    _VE,
                    _VE,
                    _VE,
                    _PI,
                    _PI,
                    1.0,
                    _PI,
                    _PI,
                    500.0,  # reasonable upper bound for goal dist
                ],
                dtype=np.float32,
            ),
        )
        self.observation_space = self._build_obs_space(self._common_obs_bounds(), task_bounds)

        self._sonar_ranges: Optional[np.ndarray] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在轨迹起点附近初始化，朝向对齐轨迹方向。"""
        state = np.zeros(12)

        if self._trajectory is not None:
            pos = self._trajectory.position(0.0).copy()
            pos[0] += self.np_random.uniform(-2.0, 2.0)
            pos[1] += self.np_random.uniform(-2.0, 2.0)
            pos[2] += self.np_random.uniform(-1.0, 1.0)
        else:
            pos = np.array([0.0, 0.0, -10.0])

        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(pos[0], pos[1])
            pos[2] = max(pos[2], seafloor_z + 3.0)

        state[0:3] = pos

        if self._trajectory is not None:
            v0 = self._trajectory.velocity(0.0)
            if np.linalg.norm(v0[:2]) > 1e-6:
                state[5] = np.arctan2(v0[1], v0[0]) + self.np_random.uniform(-0.3, 0.3)
            else:
                state[5] = self.np_random.uniform(-np.pi, np.pi)
        else:
            state[5] = self.np_random.uniform(-np.pi, np.pi)

        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """生成轨迹。"""
        if self._external_trajectory is not None:
            self._trajectory = self._external_trajectory
        else:
            traj_cfg = self._get_trajectory_config()
            self._trajectory = generate_trajectory(traj_cfg, terrain=self.terrain)

        self._trajectory_samples = self._trajectory.sample(n=20)

        self.tracker.reset()
        self.reward_model.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self._sonar_ranges = None

        return {
            'task_name': self.task_name,
            'trajectory_duration': self._trajectory.duration,
            'trajectory_length': self._trajectory.length,
            'max_position_error': self._max_position_error,
        }

    def _get_trajectory_config(self) -> TrajectoryConfig:
        """从 task_config 构建 TrajectoryConfig。"""
        tc = self._task_config
        extra = getattr(tc, 'extra', {}) or {}
        if not isinstance(extra, dict):
            extra = {}

        return TrajectoryConfig(
            type=extra.get('trajectory_type', 'sinusoidal'),
            cruise_speed=tc.cruise_speed,
            duration=tc.trajectory_duration,
            depth_range=getattr(tc, 'depth_range', (-15.0, -5.0)),
            spread=getattr(tc, 'spread', 100.0),
            n_laps=extra.get('n_laps', 1),
            amplitude=extra.get('amplitude', 30.0),
            randomness=extra.get('randomness', 0.2),
        )

    def _on_reset_complete(self) -> None:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )
        R = Rzyx(*self.vehicle.attitude)
        vel_world = R @ self.vehicle.relative_velocity[:3]
        self.tracker.update(
            t=0.0,
            vehicle_position=self.vehicle.position,
            vehicle_velocity_world=vel_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self._trajectory,
        )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """驱动 TrajectoryTracker（LOS 制导误差计算）。"""
        R = Rzyx(*self.vehicle.attitude)
        vel_world = R @ self.vehicle.relative_velocity[:3]

        self.tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity_world=vel_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self._trajectory,
        )
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )
        return self.current_time, {}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建完整的 state_dict。"""
        f = self.tracker
        pos_err_norm = float(np.linalg.norm(f.position_error))
        vel_err_norm = float(np.linalg.norm(f.velocity_error))

        duration = self._trajectory.duration
        time_progress = min(self.current_time / duration, 1.0) if duration > 0 else 0.0

        return {
            'progress': progress,
            'time_progress': time_progress,
            'cross_track_error': f.cross_track_error,
            'position_error': f.position_error,
            'velocity_error': f.velocity_error,
            'position_error_norm': pos_err_norm,
            'velocity_error_norm': vel_err_norm,
            'heading_error': f.heading_error,
            'pitch_error': f.pitch_error,
            'roll': self.vehicle.roll,
            'pitch': self.vehicle.pitch,
            'trajectory_complete': self._trajectory.is_complete(self.current_time),
            'goal_distance': float(np.linalg.norm(
                self.vehicle.position - self._trajectory.position(self._trajectory.end_time)
            )),
        }

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        return {
            'reference_path': self._trajectory,
            'reference_points': self._trajectory_samples,
        }

    def _get_task_reference_length(self) -> float:
        return self._trajectory.length if self._trajectory is not None else 0.0

    def _get_observation(self) -> np.ndarray:
        """构建观测向量（~24 维）：common + task。"""
        f = self.tracker
        obs_parts = self._build_common_observation()

        obs_parts.append(np.asarray(f.position_error, dtype=np.float32))
        obs_parts.append(np.asarray(f.velocity_error, dtype=np.float32))
        obs_parts.append(build_heading_errors(f.heading_error, f.pitch_error))

        duration = self._trajectory.duration
        time_prog = min(self.current_time / duration, 1.0) if duration > 0 else 0.0
        obs_parts.append(np.array([time_prog], dtype=np.float32))

        obs_parts.append(self._get_trajectory_curvature())

        goal_dist = float(np.linalg.norm(
            self.vehicle.position - self._trajectory.position(self._trajectory.end_time)
        ))
        obs_parts.append(np.array([goal_dist], dtype=np.float32))

        return np.concatenate(obs_parts).astype(np.float32)

    def _get_trajectory_curvature(self) -> np.ndarray:
        """前方轨迹航向变化（2 维）。"""
        t = self.current_time
        t_end = self._trajectory.end_time

        az_now, _ = self._trajectory.get_direction_angles(t)

        t_near = min(t + self.LOOKAHEAD_DT, t_end)
        az_near, _ = self._trajectory.get_direction_angles(t_near)
        delta_near = ssa(az_near - az_now)

        t_far = min(t + 2 * self.LOOKAHEAD_DT, t_end)
        az_far, _ = self._trajectory.get_direction_angles(t_far)
        delta_far = ssa(az_far - az_now)

        return np.array([delta_near, delta_far], dtype=np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算奖励。"""
        components = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor,
        )

        cfg = self._env_config
        enabled = cfg.rewards if cfg.rewards is not None else list(components.keys())
        weights = cfg.reward_weights or {}

        reward = 0.0
        info: Dict[str, float] = {}

        for name, raw_val in components.items():
            info[f'raw_{name}'] = raw_val
            if name in enabled:
                w = weights.get(name, 1.0)
                weighted = w * raw_val
                reward += weighted
                info[f'weighted_{name}'] = weighted

        info['total'] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功：轨迹完成。"""
        if state_dict.get('trajectory_complete', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=self._trajectory.length if self._trajectory else 0,
                goal_distance=state_dict.get('goal_distance', 0),
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """失败：位置误差过大 / 碰撞 / 步数用尽 / 姿态异常。"""
        pos_err = state_dict.get('position_error_norm', 0.0)
        if pos_err > self._max_position_error:
            self.termination_tracker.set_truncated(
                TerminationReason.CROSS_TRACK_EXCEEDED,
                position_error=pos_err,
            )
            return True

        heading_err = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_err > np.pi * 0.75:
            self.termination_tracker.set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_err),
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

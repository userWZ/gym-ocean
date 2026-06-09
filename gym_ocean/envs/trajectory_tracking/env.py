"""
轨迹跟踪环境 v2。

目标：跟踪时间参数化的 3D 轨迹 p_d(t)。
成功：在规定时间内到达轨迹终点，且终点误差满足阈值。
失败：位置误差过大或碰撞。

核心特性：
- 使用 TrajectoryTracker（LOS 制导）计算误差
  heading_error / pitch_error 是相对 LOS 修正方向，
  不是相对轨迹切线——给 agent 提供"应该往哪转"的直接信号
- 独立的 trajectory_generator（解析参数方程）
- 精简观测空间（~24 维）

和 PathFollowingEnv 的区别：
- PathFollowingEnv 的参考是空间路径，只关心“走到路径哪里”。
- TrajectoryTrackingEnv 的参考是 p_d(t)，同一位置在不同时间含义不同；
  因此 state_dict 会额外包含 time_progress、position_error、velocity_error。
- 成功判定发生在轨迹结束时刻附近，不能只看是否曾接近终点。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components.generation.trajectory_generator import Trajectory
from ..components.navigation.trajectory_tracker import TrajectoryTracker
from ..components.generation.trajectory_generator import generate_trajectory, TrajectoryConfig
from ..components.observation import (
    build_heading_errors,
    ObsBounds,
)
from ..components import TerminationReason
from .rewards import TrajectoryTrackingReward
from ...utils import ssa


class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境 v2。

    观测空间 (~24 维):
        - 载具状态 (9维): 线速度 + 姿态 + 角速度 (m/s, rad, rad/s)
        - 海流速度 (3维, 可选): NED (m/s)
        - 位置误差 (3维): NED 3D 误差 (m)
        - 速度误差 (3维): NED 3D 速度误差 (m/s)
        - 航向/俯仰误差 (2维): 相对于 LOS 制导方向 (rad)
        - 时间进度 (1维): t / T ∈ [0, 1]
        - 前方轨迹曲率 (2维): 当前和前方航向变化 (rad)
        - 到终点距离 (1维): 欧氏距离 (m)
    """

    task_name = "trajectory_tracking"

    MAX_POS_ERROR_NORM = 20.0
    MAX_VEL_ERROR_NORM = 5.0
    LOOKAHEAD_DT = 5.0

    def __init__(self, trajectory: Optional[Trajectory] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)

        # 这些阈值同时影响 observation bounds、reward 和 termination。
        # 外部传入 trajectory 时仍使用 task_config 的误差阈值。
        self._max_position_error = self.task_config.max_position_error
        self._goal_threshold = self.task_config.goal_threshold
        self._trajectory_duration = self.task_config.trajectory_duration
        self._cruise_speed = self.task_config.cruise_speed

        self._trajectory: Optional[Trajectory] = None
        self._trajectory_samples: Optional[np.ndarray] = None
        # TrajectoryTracker 每步读取 p_d(t)、v_d(t)，输出 LOS 修正方向上的
        # heading/pitch error；环境负责把这些误差放入观测和 reward state。
        self.tracker = TrajectoryTracker(
            lookahead_distance=self.task_config.lookahead_distance,
            cruise_speed=self.task_config.cruise_speed,
            enable_speed_control=True,
        )

        reward_configs = self.env_config.reward_configs
        self.reward_model = TrajectoryTrackingReward(
            tracking_cfg=reward_configs.get("tracking", {}),
            attitude_cfg=reward_configs.get("attitude", {}),
            max_position_error=self._max_position_error,
        )

        self._init_fls()
        self._init_dvl()

        _PI = float(np.pi)
        _PE = self.MAX_POS_ERROR_NORM  # 20.0
        _VE = self.MAX_VEL_ERROR_NORM  # 5.0
        # 任务观测顺序必须与 _build_task_observation() 一致。
        # bounds 选择“合理物理范围”而非训练归一化范围，归一化交给训练侧。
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
        self.observation_space = self._build_obs_space(task_bounds)

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在轨迹起点附近初始化，朝向对齐轨迹方向。"""
        state = np.zeros(12)

        if self._trajectory is not None:
            # 初始扰动保留少量误差，避免策略只见到完美起步的退化样本。
            pos = self._trajectory.position(0.0).copy()
            pos[0] += self.np_random.uniform(-2.0, 2.0)
            pos[1] += self.np_random.uniform(-2.0, 2.0)
            pos[2] += self.np_random.uniform(-1.0, 1.0)
        else:
            pos = np.array([0.0, 0.0, -10.0])

        if self.terrain is not None:
            # 轨迹生成不一定知道真实 terrain margin；出生点再次兜底，避免
            # 一开局穿地导致训练样本无意义。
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
            # 外部轨迹用于测试或固定 benchmark；不再额外采样。
            self._trajectory = self._external_trajectory
        else:
            traj_cfg = self._get_trajectory_config()
            # generate_trajectory 负责解析 straight/circle/helix 等参数化形式。
            self._trajectory = generate_trajectory(
                traj_cfg,
                terrain=self.terrain,
                rng=self.np_random,
            )

        # 样本点主要供障碍物生成和渲染/调试使用，不参与轨迹积分。
        self._trajectory_samples = self._trajectory.sample(n=20)

        self.tracker.reset()
        self.reward_model.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self._sonar_ranges = None

        return {
            "task_name": self.task_name,
            "trajectory_duration": self._trajectory.duration,
            "trajectory_length": self._trajectory.length,
            # reference_length 给能耗统计使用；trajectory.length 与 duration 分开，
            # 因为同一路径长度可以对应不同速度计划。
            "reference_length": self._trajectory.length,
            "max_position_error": self._max_position_error,
            "goal_threshold": self._goal_threshold,
        }

    def _get_trajectory_config(self) -> TrajectoryConfig:
        """从 task_config 构建 TrajectoryConfig。"""
        return TrajectoryConfig(
            type=self.task_config.trajectory_type,
            cruise_speed=self.task_config.cruise_speed,
            duration=self.task_config.trajectory_duration,
            depth_range=self.task_config.depth_range,
            spread=self.task_config.spread,
            n_laps=self.task_config.n_laps,
            amplitude=self.task_config.amplitude,
            randomness=self.task_config.randomness,
            seed=self.task_config.seed,
        )

    def _on_reset_complete(self) -> None:
        # 首帧需要 tracker 已经基于 t=0 计算 position/velocity/LOS 误差。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )
        self.tracker.update(
            t=0.0,
            vehicle_position=self.vehicle.position,
            vehicle_velocity_world=self.vehicle.velocity,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self._trajectory,
        )

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """驱动 TrajectoryTracker（LOS 制导误差计算）并返回任务状态。"""
        # 轨迹任务必须使用 current_time，而不是路径投影进度。相同空间位置在
        # 不同 t 下对应不同 reference state。
        self.tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity_world=self.vehicle.velocity,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self._trajectory,
        )
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        position_error_magnitude = float(np.linalg.norm(self.tracker.position_error))
        velocity_error_magnitude = float(np.linalg.norm(self.tracker.velocity_error))

        duration = self._trajectory.duration
        # time_progress 是观测里的归一化时间；progress 保留仿真秒数，给能耗和
        # info 使用时更直观。
        time_progress = min(self.current_time / duration, 1.0) if duration > 0 else 0.0

        goal_distance = float(
            np.linalg.norm(
                self.vehicle.position - self._trajectory.position(self._trajectory.end_time)
            )
        )

        return {
            # 本任务以仿真时间作为 progress 标量
            "progress": self.current_time,
            "time_progress": time_progress,
            "cross_track_error": self.tracker.cross_track_error,
            "position_error": self.tracker.position_error,
            "velocity_error": self.tracker.velocity_error,
            "position_error_magnitude": position_error_magnitude,
            "velocity_error_magnitude": velocity_error_magnitude,
            "heading_error": self.tracker.heading_error,
            "pitch_error": self.tracker.pitch_error,
            "roll": self.vehicle.roll,
            "pitch": self.vehicle.pitch,
            "trajectory_complete": self._trajectory.is_complete(self.current_time),
            "goal_distance": goal_distance,
            "terminal_goal_reached": goal_distance <= self._goal_threshold,
        }

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        # 障碍物生成器可以沿轨迹采样点布障，同时避开连续 reference_path。
        return {
            "reference_path": self._trajectory,
            "reference_points": self._trajectory_samples,
        }

    def _build_task_observation(self) -> list:
        # 观测顺序必须和 __init__ 中 task_bounds 完全一致。
        duration = self._trajectory.duration
        time_prog = min(self.current_time / duration, 1.0) if duration > 0 else 0.0
        goal_dist = float(
            np.linalg.norm(
                self.vehicle.position - self._trajectory.position(self._trajectory.end_time)
            )
        )
        return [
            np.asarray(self.tracker.position_error, dtype=np.float32),
            np.asarray(self.tracker.velocity_error, dtype=np.float32),
            build_heading_errors(self.tracker.heading_error, self.tracker.pitch_error),
            np.array([time_prog], dtype=np.float32),
            self._get_trajectory_curvature(),
            np.array([goal_dist], dtype=np.float32),
        ]

    def _get_trajectory_curvature(self) -> np.ndarray:
        """前方轨迹航向变化（2 维）。"""
        t = self.current_time
        t_end = self._trajectory.end_time

        az_now, _ = self._trajectory.get_direction_angles(t)

        # 两个 lookahead 的方位变化给策略一个“前方要转弯”的预告信号。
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
                # reward_calculator 返回未加权分量；这里统一根据 config 开关和
                # weights 做最终标量奖励，便于日志同时记录 raw/weighted。
                w = weights.get(name, 1.0)
                weighted = w * raw_val
                reward += weighted
                info[f"weighted_{name}"] = weighted

        info["total"] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功：轨迹结束且终点误差满足阈值。"""
        # 不能“中途接近终点”就成功，因为目标是按时间跟踪整条轨迹。
        if state_dict.get("trajectory_complete", False) and state_dict.get(
            "terminal_goal_reached", False
        ):
            self.termination_tracker.set_success(
                progress=state_dict.get("progress", 0),
                path_length=self._trajectory.length if self._trajectory else 0,
                goal_distance=state_dict.get("goal_distance", 0),
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """失败：位置误差过大 / 终点未到达 / 碰撞 / 步数用尽 / 姿态异常。"""
        pos_err = state_dict.get("position_error_magnitude", 0.0)
        if pos_err > self._max_position_error:
            # 这里沿用 CROSS_TRACK_EXCEEDED 作为“偏离参考过大”的通用原因。
            self.termination_tracker.set_truncated(
                TerminationReason.CROSS_TRACK_EXCEEDED,
                position_error=pos_err,
            )
            return True

        if state_dict.get("trajectory_complete", False) and not state_dict.get(
            "terminal_goal_reached", False
        ):
            self.termination_tracker.set_truncated(
                TerminationReason.GOAL_NOT_REACHED,
                goal_distance=state_dict.get("goal_distance", 0.0),
                goal_threshold=self._goal_threshold,
            )
            return True

        heading_err = abs(state_dict.get("heading_error", 0.0))
        if self.step_count > 200 and heading_err > np.pi * 0.75:
            # 给前 200 step 宽限，避免随机出生的初始修正阶段过早被判失败。
            self.termination_tracker.set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_err),
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> "TerminationReason":
        return self.termination_tracker.reason

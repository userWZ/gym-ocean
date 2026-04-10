"""
路径跟踪环境 v2。

目标：跟踪预定义的 QPMI 路径并到达终点。
成功：到达最后一个航路点 / 距离终点 < goal_threshold。
失败：碰撞或路径偏离过大。

v2 改进（以 TerrainFollowingEnv 为基准）：
- PathFollower + WaypointManager → PathProgressTracker
- 保留 FLS 障碍感知，统一到共享 observation 组件
- 精简奖励组件
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathProgressTracker
from ..components.generation import PathGenerator
from ..components.observation import (
    normalize_heading_errors,
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
)
from ..components import TerminationReason
from .rewards import PathFollowingReward


class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境 v2。

    观测空间 (~38 维):
        - 载具状态 (9维): 线速度 + 姿态 + 角速度
        - 海流速度 (3维, 可选)
        - 航向/俯仰误差 (2维)
        - FLS 距离 (默认 24 维)

    奖励组件 (v2):
        - tracking: 路径跟踪（cross_track + heading + progress）
        - waypoint_bonus: 航点通过即时奖励
        - completion: 到达终点奖励
        - collision: 碰撞惩罚
    """

    task_name = 'path_following'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        cfg = self._env_config
        tc = self._task_config
        self._max_cross_track_error = tc.max_cross_track_error
        self._goal_threshold = tc.goal_threshold
        self._acceptance_radius = tc.waypoint_acceptance

        self._lookahead_distance = tc.lookahead_distance
        self._cruise_speed = tc.cruise_speed

        self.path_generator = PathGenerator()
        self._path = None
        self._waypoints = None
        self.tracker: Optional[PathProgressTracker] = None

        reward_configs = cfg.reward_configs
        self.reward_model = PathFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            accept_rad=self._acceptance_radius,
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

        task_obs = 2  # heading/pitch error
        obs_dim = self._common_obs_dim() + task_obs

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        self._sonar_ranges: Optional[np.ndarray] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在路径起点附近随机化位置和朝向。"""
        state = np.zeros(12)
        waypoints = self._waypoints

        if waypoints is None or len(waypoints) == 0:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state

        base_pos = waypoints[0].copy()
        base_pos[0] += self.np_random.uniform(-5.0, 5.0)
        base_pos[1] += self.np_random.uniform(-5.0, 5.0)
        base_pos[2] += self.np_random.uniform(-2.0, 2.0)
        state[0:3] = base_pos

        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            state[5] = np.arctan2(delta[1], delta[0]) + self.np_random.uniform(-np.pi / 4, np.pi / 4)
        else:
            state[5] = self.np_random.uniform(-np.pi, np.pi)

        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """生成路径并初始化 PathProgressTracker。"""
        path_cfg = self._task_config.path
        if path_cfg.type != 'none':
            self._path, self._waypoints = self.path_generator.generate(
                path_cfg, self.terrain, self.bounds, current=self.current,
            )
        else:
            raise ValueError("PathFollowingEnv requires path.type != 'none'")

        self._validate_task_setup()

        self.tracker = PathProgressTracker(
            path=self._path,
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
            'task_name': self.task_name,
            'path_length': self._path.length,
            'max_cross_track_error': self._max_cross_track_error,
            'goal_threshold': self._goal_threshold,
        }

    def _on_reset_complete(self) -> None:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )
        self.tracker.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
        )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """驱动 PathProgressTracker + sonar scan。"""
        self.tracker.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
        )
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )
        progress = self.tracker.progress

        waypoint_info = {
            'current_waypoint_index': self.tracker.waypoint_index,
            'n_waypoints': self.tracker.n_waypoints,
            'all_reached': self.tracker.all_waypoints_reached,
            'goal_distance': self.tracker.get_distance_to_goal(self.vehicle.position),
        }

        return progress, {'waypoints': waypoint_info}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        norm = self.tracker.get_normalized_errors()
        waypoint_info = task_step_info['waypoints']

        return {
            'progress': progress,
            'path_length': self._path.length,
            'cross_track_error': self.tracker.cross_track_error,
            'heading_error': self.tracker.heading_error,
            'pitch_error': self.tracker.pitch_error,
            'chi_error': norm['heading_error_norm'],
            'upsilon_error': norm['pitch_error_norm'],
            'reached_goal': waypoint_info.get('all_reached', False),
            'goal_distance': waypoint_info.get('goal_distance', 0.0),
        }

    def _get_observation(self) -> np.ndarray:
        """构建观测向量：载具状态 + 洋流 + 航向误差 + 声纳 + 能量。"""
        obs_parts = [self._obs_vehicle()]

        current_obs = self._obs_current()
        if current_obs is not None:
            obs_parts.append(current_obs)

        chi_error = self.tracker.heading_error if self.tracker else 0.0
        upsilon_error = self.tracker.pitch_error if self.tracker else 0.0
        obs_parts.append(normalize_heading_errors(chi_error, upsilon_error))

        for part in (self._obs_fls(), self._obs_dvl(), self._obs_energy()):
            if part is not None:
                obs_parts.append(part)

        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励。"""
        if self.tracker.waypoint_just_passed:
            state_dict['waypoint_just_passed'] = True
            state_dict['waypoint_index'] = self.tracker._prev_waypoint_index
            state_dict['total_waypoints'] = self.tracker.n_waypoints
        else:
            state_dict['waypoint_just_passed'] = False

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

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        return {
            'reference_path': self._path,
            'reference_points': self._waypoints,
        }

    def _get_task_reference_length(self) -> float:
        return self._path.length if self._path is not None else 0.0

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """成功：到达终点。"""
        if state_dict.get('reached_goal', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=state_dict.get('goal_distance', 0),
            )
            return True

        goal_distance = state_dict.get('goal_distance', float('inf'))
        if goal_distance < self._goal_threshold:
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=goal_distance,
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """失败：路径偏离 / 航向异常 / 碰撞 / 步数用尽。"""
        if self.termination_tracker.check_path_deviation(
            state_dict, max_cross_track_error=self._max_cross_track_error,
        ):
            return True

        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_error > np.pi * 0.75:
            self.termination_tracker.set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error),
            )
            return True

        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

    def _validate_task_setup(self) -> None:
        """校验路径约束。"""
        if self._path is None:
            raise ValueError("PathFollowingEnv requires a generated path.")

        waypoints = getattr(self._path, 'waypoints', None)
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

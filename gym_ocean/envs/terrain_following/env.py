"""
地形跟踪环境 v2。

目标：在复杂海底地形上方保持目标高度并跟踪路径。
成功：到达最后一个航路点。
失败：碰撞海底或路径偏离过大。

v2 改进：
- 移除 225 维声纳，新增前视地形剖面 + 地形梯度观测（243→28 维）
- 新增碰撞缓冲机制（3 次碰撞机会，而非立即终止）
- 放宽终止条件
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathProgressTracker
from ..components.generation import generate_terrain_following_waypoints
from ..components.observation import (
    normalize_heading_errors,
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
)
from ..components import TerminationReason
from .rewards import TerrainFollowingReward
from ...utils.QPMI import QPMI


class TerrainFollowingEnv(BaseAUVEnv):
    """
    地形跟踪环境 v2 - 继承 BaseAUVEnv。

    v2 改进:
    - 观测空间从 243 维降至 ~28 维
    - 移除声纳，新增前视地形剖面 + 地形梯度
    - 碰撞缓冲机制（可配置碰撞容忍次数）
    - 航点通过即时奖励

    观测空间 (28维):
        - 载具状态 (9维): 线速度 + 姿态 + 角速度
        - 海流速度 (3维, 可选)
        - 航向/俯仰误差 (2维)
        - 前视地形剖面 (10维): 前方 5-50m 的地形高度差
        - 地形梯度 (2维): 当前位置 + 前方梯度
        - 净空误差 (1维)
        - 绝对净空高度 (1维)

    奖励组件 (v2):
        - tracking: 路径跟踪（cross_track + heading + progress）
        - clearance: 高度保持（连续势能场）
        - waypoint_bonus: 航点通过即时奖励
        - attitude: 姿态稳定性
    """

    task_name = 'terrain_following'

    MAX_CLEARANCE_NORM = 30.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        cfg = self._env_config
        tc = self._task_config
        self._max_cross_track_error = tc.max_cross_track_error
        self._goal_threshold = tc.goal_threshold
        self._acceptance_radius = tc.waypoint_acceptance

        self._path_length = tc.path.spread
        self._clearance_range = tc.clearance_range
        self._target_clearance = np.mean(self._clearance_range)
        self._n_waypoints = tc.path.n_waypoints

        extra = getattr(tc, 'extra', {}) or {}
        if isinstance(extra, dict):
            self._max_collisions = extra.get('max_collisions', 3)
            self._collision_penalty = extra.get('collision_penalty', -20.0)
        else:
            self._max_collisions = getattr(extra, 'max_collisions', 3)
            self._collision_penalty = getattr(extra, 'collision_penalty', -20.0)
        self._collision_count = 0

        self._path = None
        self._waypoints = None
        self.tracker: Optional[PathProgressTracker] = None

        reward_configs = cfg.reward_configs
        self.reward_model = TerrainFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            clearance_cfg=reward_configs.get('clearance', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            target_clearance=self._target_clearance,
            accept_rad=self._acceptance_radius,
        )

        self._lookahead_distance = tc.lookahead_distance
        self._cruise_speed = tc.cruise_speed

        if tc.enable_fls:
            fls_cfg_data = tc.fls or {}
            if isinstance(fls_cfg_data, dict) and fls_cfg_data:
                self.fls = FLS(FLSConfig.from_dict(fls_cfg_data))
            else:
                self.fls = FLS(FLSConfig.terrain_profile())
        else:
            self.fls = None

        if tc.enable_dvl:
            dvl_raw = tc.dvl or {}
            self.dvl = DVL(DVLConfig.from_dict(dvl_raw))
        else:
            self.dvl = None

        task_obs = 2 + 1 + 1  # heading/pitch error + clearance error + absolute clearance
        obs_dim = self._common_obs_dim() + task_obs

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        self._sonar_ranges: Optional[np.ndarray] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在第一个航点附近随机化位置和朝向。"""
        state = np.zeros(12)
        waypoints = self._waypoints

        base_pos = waypoints[0].copy()
        base_pos[0] += self.np_random.uniform(-3.0, 3.0)
        base_pos[1] += self.np_random.uniform(-3.0, 3.0)
        base_pos[2] += self.np_random.uniform(-1.5, 1.5)
        state[0:3] = base_pos

        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            state[5] = np.arctan2(delta[1], delta[0]) + self.np_random.uniform(-np.pi/4, np.pi/4)
        else:
            state[5] = self.np_random.uniform(-np.pi, np.pi)

        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """生成贴地路径和障碍物。"""
        waypoints = generate_terrain_following_waypoints(
            terrain=self.terrain,
            n_waypoints=self._n_waypoints,
            spread=self._path_length,
            clearance_range=self._clearance_range,
            y_amplitude=self._task_config.y_amplitude,
            randomness=self._task_config.randomness,
            seed=None,
            current=self.current,
        )
        self._path = QPMI(waypoints)
        self._waypoints = waypoints

        self.tracker = PathProgressTracker(
            path=self._path,
            lookahead_distance=self._lookahead_distance,
            cruise_speed=self._cruise_speed,
            enable_speed_control=True,
        )

        self.reward_model.reset()
        self._collision_count = 0
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self._sonar_ranges = None

        return {
            'task_name': self.task_name,
            'n_waypoints': self._n_waypoints,
            'path_length': self._path.length,
            'target_clearance': self._target_clearance,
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
        """执行地形跟踪任务步骤。"""
        tracker_result = self.tracker.update(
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
        clearance = self._compute_clearance()

        waypoint_info = {
            'current_waypoint_index': self.tracker.waypoint_index,
            'n_waypoints': self.tracker.n_waypoints,
            'all_reached': self.tracker.all_waypoints_reached,
            'goal_distance': self.tracker.get_distance_to_goal(self.vehicle.position),
        }

        return progress, {
            'waypoints': waypoint_info,
            'tracker': tracker_result,
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'cross_track_error': self.tracker.cross_track_error,
            'clearance_error': abs(clearance - self._target_clearance),
            'path_length': self._path.length,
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
        norm = self.tracker.get_normalized_errors()
        waypoint_info = task_step_info['waypoints']
        clearance = task_step_info['clearance']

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
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'clearance_error': abs(clearance - self._target_clearance),
        }

    def _get_observation(self) -> np.ndarray:
        obs_parts = [self._obs_vehicle()]

        current_obs = self._obs_current()
        if current_obs is not None:
            obs_parts.append(current_obs)

        chi_error = self.tracker.heading_error if self.tracker else 0.0
        upsilon_error = self.tracker.pitch_error if self.tracker else 0.0
        obs_parts.append(normalize_heading_errors(chi_error, upsilon_error))

        fls = self._obs_fls()
        if fls is not None:
            obs_parts.append(fls)

        clearance = self._compute_clearance()
        clearance_error = (clearance - self._target_clearance) / self._target_clearance
        obs_parts.append(np.array([np.clip(clearance_error, -1.0, 1.0)], dtype=np.float32))

        clearance_norm = clearance / self.MAX_CLEARANCE_NORM
        obs_parts.append(np.array([np.clip(clearance_norm, -1.0, 1.0)], dtype=np.float32))

        for part in (self._obs_dvl(), self._obs_energy()):
            if part is not None:
                obs_parts.append(part)

        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励 v2（含航点通过奖励）。"""
        if self.tracker.waypoint_just_passed:
            state_dict['waypoint_just_passed'] = True
            state_dict['waypoint_index'] = self.tracker._prev_waypoint_index
            state_dict['total_waypoints'] = self.tracker.n_waypoints
        else:
            state_dict['waypoint_just_passed'] = False

        components = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor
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
        """检查是否成功完成任务。"""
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
        """
        检查是否失败截断 (v2: 碰撞缓冲 + 放宽条件)。
        """

        # 1. 路径偏离过大
        if self.termination_tracker.check_path_deviation(
            state_dict, max_cross_track_error=self._max_cross_track_error
        ):
            return True

        # 2. 航向误差过大（v2: 放宽到 135°）
        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_error > np.pi * 0.75:
            self.termination_tracker.set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error),
            )
            return True

        # 3. v2 碰撞缓冲
        obstacle_collision = state_dict.get('collided', False)
        seafloor_collision = state_dict.get('seafloor_collision', False)
        if obstacle_collision or seafloor_collision:
            self._collision_count += 1
            if self._collision_count > self._max_collisions:
                reason = (TerminationReason.COLLISION_OBSTACLE
                         if obstacle_collision
                         else TerminationReason.COLLISION_SEAFLOOR)
                self.termination_tracker.set_truncated(
                    reason,
                    collision_count=self._collision_count
                )
                return True

        # 4. 基础截断（步数、奖励、姿态），跳过碰撞（已在上面处理），放宽姿态
        extra = getattr(self._task_config, 'extra', {}) or {}
        tf_max_roll = extra.get('max_roll', 1.31) if isinstance(extra, dict) else 1.31
        tf_max_pitch = extra.get('max_pitch', 1.48) if isinstance(extra, dict) else 1.48
        return self._check_base_truncation(
            state_dict,
            skip_collision=True,
            max_roll=tf_max_roll,
            max_pitch=tf_max_pitch,
        )

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

"""
地形跟踪环境。

目标：在复杂海底地形上方保持目标高度并跟踪路径。
成功：到达最后一个航路点。
失败：碰撞海底或路径偏离过大。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathFollower, WaypointManager
from ..components.waypoint_generator import generate_terrain_following_waypoints
from ..components.observation_utils import (
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_energy_state,
    process_sonar,
)
from ..components import TerminationReason
from .rewards import TerrainFollowingReward
from ...utils.QPMI import QPMI


class TerrainFollowingEnv(BaseAUVEnv):
    """
    地形跟踪环境 - 继承 BaseAUVEnv。
    
    与 PathFollowingEnv 的区别:
    - 地形/洋流/边界由 BaseAUVEnv 通过 EnvironsConfig 生成
    - 路径和障碍物由任务层自行生成（贴地航点）
    - 专注于地形跟踪任务（保持与海底的目标距离）
    
    奖励组件:
        - tracking: 路径跟踪奖励（cross_track + heading + pitch + progress）
        - clearance: 高度保持奖励（与目标高度的偏差）
        - roll_stability: 姿态稳定性惩罚
        - smoothness: 动作平滑度惩罚
        - energy: 能耗惩罚/效率奖励
    """

    task_name = 'terrain_following'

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
        
        self.path_follower = PathFollower(
            lookahead_distance=tc.lookahead_distance,
            cruise_speed=tc.cruise_speed,
            enable_speed_control=True
        )
        self.waypoint_manager = None
        
        reward_configs = cfg.reward_configs
        self.reward_model = TerrainFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            clearance_cfg=reward_configs.get('clearance', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            target_clearance=self._target_clearance,
            accept_rad=self._acceptance_radius,
        )
        
        sonar_cfg = cfg.sonar
        if getattr(sonar_cfg, "downsample", False):
            sonar_size = sonar_cfg.downsampled_size[0] * sonar_cfg.downsampled_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        obs_dim = 9 + 2 + sonar_size + 1  # vehicle + heading errors + sonar + clearance
        if cfg.observe_current:
            obs_dim += 3
        if cfg.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )
        
        self._obs_buffer = np.zeros(obs_dim, dtype=np.float32)
        self._cached_clearance: Optional[float] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在第一个航点附近随机化位置和朝向。"""
        state = np.zeros(12)
        waypoints = self.path.waypoints

        base_pos = waypoints[0].copy()
        base_pos[0] += np.random.uniform(-3.0, 3.0)
        base_pos[1] += np.random.uniform(-3.0, 3.0)
        base_pos[2] += np.random.uniform(-1.5, 1.5)
        state[0:3] = base_pos

        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            state[5] = np.arctan2(delta[1], delta[0]) + np.random.uniform(-np.pi/4, np.pi/4)
        else:
            state[5] = np.random.uniform(-np.pi, np.pi)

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
        self.path = QPMI(waypoints)
        
        self.waypoints = waypoints
        self._generate_obstacles()
        
        self.waypoint_manager = WaypointManager(
            waypoints, acceptance_radius=self._acceptance_radius
        )
        
        self.path_follower.reset()
        self.reward_model.reset()
        self._cached_clearance = None
        
        return {
            'task_name': self.task_name,
            'n_waypoints': self._n_waypoints,
            'path_length': self.path.length,
            'target_clearance': self._target_clearance,
        }

    def _on_reset_complete(self) -> None:
        """Vehicle/sensors 就绪后更新 PathFollower。"""
        progress = self.path.get_closest_u(
            self.vehicle.position, self.waypoint_manager.current_waypoint_index
        )
        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress,
        )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """执行地形跟踪任务步骤。"""
        progress = self.path.get_closest_u(
            self.vehicle.position, self.waypoint_manager.current_waypoint_index
        )

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress,
        )

        waypoint_info = self.waypoint_manager.update(self.vehicle.position, progress)
        waypoint_info['goal_distance'] = self.waypoint_manager.get_distance_to_goal(
            self.vehicle.position
        )

        self._cached_clearance = self._compute_clearance()
        
        return progress, {
            'waypoints': waypoint_info,
            'clearance': self._cached_clearance,
            'target_clearance': self._target_clearance,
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
        tracking = self.path_follower.get_normalized_errors()
        waypoint_info = task_step_info['waypoints']
        clearance = task_step_info['clearance']

        return {
            'progress': progress,
            'path_length': self.path.length,
            'cross_track_error': self.path_follower.cross_track_error,
            'heading_error': tracking['heading_error_norm'] * np.pi,
            'pitch_error': tracking['pitch_error_norm'] * np.pi,
            'chi_error': tracking['heading_error_norm'],
            'upsilon_error': tracking['pitch_error_norm'],
            'reached_goal': waypoint_info.get('all_reached', False),
            'goal_distance': waypoint_info.get('goal_distance', 0.0),
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'clearance_error': abs(clearance - self._target_clearance),
        }

    def _get_observation(self) -> np.ndarray:
        """构建观测向量，写入预分配 buffer。"""
        buf = self._obs_buffer
        idx = 0
        
        # 1. 载具状态 (9维)
        vehicle_obs = normalize_vehicle_state(self.vehicle)
        n = len(vehicle_obs)
        buf[idx:idx + n] = vehicle_obs
        idx += n
        
        # 2. 海流速度 (3维，如果启用)
        if self._env_config.observe_current:
            current_vel = self.current(self.vehicle.state) if self.current is not None else np.zeros(3)
            current_obs = normalize_current_velocity(current_vel)
            n = len(current_obs)
            buf[idx:idx + n] = current_obs
            idx += n
        
        # 3. 航向误差 (2维，归一化到 [-1, 1])
        buf[idx] = np.clip(self.path_follower.heading_error / np.pi, -1.0, 1.0)
        buf[idx + 1] = np.clip(self.path_follower.pitch_error / np.pi, -1.0, 1.0)
        idx += 2
        
        # 4. 声纳观测
        sonar_cfg = self._env_config.sonar
        sonar_obs = process_sonar(
            self.sensor_system.get_sensor_readings(),
            downsample=sonar_cfg.downsample,
            target_size=tuple(sonar_cfg.downsampled_size),
        )
        n = len(sonar_obs)
        buf[idx:idx + n] = sonar_obs
        idx += n
        
        # 5. 能量状态 (3维，如果启用)
        if self._env_config.energy_enabled:
            energy_obs = normalize_energy_state(self.energy_monitor)
            n = len(energy_obs)
            buf[idx:idx + n] = energy_obs
            idx += n
        
        # 6. 地形净空误差 (1维) — 复用 _task_step 的缓存
        clearance = self._cached_clearance if self._cached_clearance is not None else self._compute_clearance()
        buf[idx] = np.clip((clearance - self._target_clearance) / 10.0, -1.0, 1.0)
        
        return buf.copy()

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励。"""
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

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """检查是否成功完成任务。"""
        self.termination_tracker.set_step_count(self._step_count)
        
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
        """检查是否失败截断。"""
        self.termination_tracker.set_step_count(self._step_count)
        
        if self.termination_tracker.check_path_deviation(
            state_dict, max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_error > np.pi * 0.6:
            self.termination_tracker._set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error),
            )
            return True
        
        return self._check_base_truncation(state_dict)

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

    def get_termination_info(self) -> Dict[str, Any]:
        return self.termination_tracker.get_termination_info().to_dict()

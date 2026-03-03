"""
逐航点导航环境。

核心思想：
- 不使用连续路径横向误差作为主目标
- 只要求逐个到达 waypoint
- 保留地形净空观测与碰撞约束，便于评估 SafeRL 在低净空场景的收益
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ...environment.obstacles.generator import ObstacleGenerator
from ...utils import ssa
from ...utils.QPMI import QPMI
from ..base_env import BaseAUVEnv
from ..components import TerminationReason, TerminationTracker
from ..components.navigation import WaypointManager
from ..components.waypoint_generator import generate_terrain_following_waypoints, generate_waypoints
from .rewards import WaypointNavigationReward


class WaypointNavigationEnv(BaseAUVEnv):
    """逐航点导航环境（无路径跟踪约束）。"""

    task_name = 'waypoint_navigation'

    TERRAIN_PROFILE_N_POINTS = 10
    TERRAIN_PROFILE_MIN_DIST = 5.0
    TERRAIN_PROFILE_MAX_DIST = 50.0
    TERRAIN_PROFILE_NORM = 50.0
    TERRAIN_GRADIENT_NORM = 1.0
    MAX_CLEARANCE_NORM = 30.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        cfg = self._env_config
        tc = self._task_config

        self._acceptance_radius = tc.waypoint_acceptance
        self._goal_threshold = tc.goal_threshold
        self._max_waypoint_distance = tc.max_cross_track_error

        self._n_waypoints = tc.path.n_waypoints
        self._path_length = tc.path.spread
        self._clearance_range = tc.path.clearance_range
        self._target_clearance = float(np.mean(self._clearance_range))

        extra = getattr(tc, 'extra', {}) or {}
        self._max_collisions = extra.get('max_collisions', 3)
        self._collision_count = 0

        self.termination_tracker = TerminationTracker(verbose=False)
        self.obstacle_generator = ObstacleGenerator()

        reward_configs = cfg.reward_configs
        tracking_cfg = reward_configs.get('tracking', {})
        clearance_cfg = reward_configs.get('clearance', {})
        obstacle_cfg = reward_configs.get('obstacle_avoidance', {})

        self.reward_model = WaypointNavigationReward(
            tracking_cfg=tracking_cfg,
            clearance_cfg=clearance_cfg,
            obstacle_cfg=obstacle_cfg,
            target_clearance=self._target_clearance,
        )

        import gymnasium as gym

        base_obs = 9
        if cfg.observe_current:
            base_obs += 3
        base_obs += 2
        base_obs += self.TERRAIN_PROFILE_N_POINTS
        base_obs += 2
        base_obs += 1
        base_obs += 1

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs,),
            dtype=np.float32,
        )

        self.waypoints: Optional[np.ndarray] = None
        self._route_length = 1.0
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._prev_waypoint_index = 0

        self._heading_error = 0.0
        self._pitch_error = 0.0
        self._current_waypoint_distance = 0.0

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)

        if self.waypoints is None or len(self.waypoints) == 0:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state

        base_pos = self.waypoints[0].copy()
        base_pos[0] += np.random.uniform(-3.0, 3.0)
        base_pos[1] += np.random.uniform(-3.0, 3.0)
        base_pos[2] += np.random.uniform(-1.5, 1.5)
        state[0:3] = base_pos

        if len(self.waypoints) > 1:
            delta = self.waypoints[1] - self.waypoints[0]
            heading = np.arctan2(delta[1], delta[0])
            state[5] = heading + np.random.uniform(-np.pi / 4, np.pi / 4)
        else:
            state[5] = np.random.uniform(-np.pi, np.pi)

        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        path_cfg = self._task_config.path
        custom_waypoints = getattr(path_cfg, 'waypoints', None)
        path_type = getattr(path_cfg, 'type', 'terrain_following')

        if custom_waypoints is not None and len(custom_waypoints) >= 2:
            waypoints = np.asarray(custom_waypoints, dtype=float)
        elif self.terrain is not None and path_type in ('terrain_following', 'waypoint_navigation', 'waypoints'):
            waypoints = generate_terrain_following_waypoints(
                terrain=self.terrain,
                n_waypoints=self._n_waypoints,
                spread=self._path_length,
                clearance_range=self._clearance_range,
                y_amplitude=path_cfg.y_amplitude,
                randomness=path_cfg.randomness,
                seed=None,
            )
        else:
            waypoints = generate_waypoints(
                n_waypoints=self._n_waypoints,
                mode='curved',
                depth_range=path_cfg.depth_range,
                spread=self._path_length,
            )

        self.waypoints = np.asarray(waypoints, dtype=float)
        self.path = QPMI(self.waypoints)

        if len(self.waypoints) > 1:
            self._route_length = float(np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1).sum())
        else:
            self._route_length = 1.0

        obs_cfg = self._task_config.obstacles
        if (obs_cfg.count is not None and obs_cfg.count > 0) or obs_cfg.preset != 'none':
            self.obstacles = self.obstacle_generator.generate(
                obs_cfg,
                path=self.path,
                waypoints=self.waypoints,
                bounds=self.bounds,
                terrain=self.terrain,
            )

        self.waypoint_manager = WaypointManager(
            self.waypoints,
            acceptance_radius=self._acceptance_radius,
        )

        self._last_waypoint_info = self._empty_waypoint_info()
        self._prev_waypoint_index = 0
        self._collision_count = 0
        self._heading_error = 0.0
        self._pitch_error = 0.0
        self._current_waypoint_distance = 0.0

        self.reward_model.reset()
        self.termination_tracker.reset()

        return {
            'task_name': self.task_name,
            'n_waypoints': int(len(self.waypoints)),
            'route_length': self._route_length,
            'target_clearance': self._target_clearance,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        _, info = super().reset(seed=seed, options=options)
        self._update_guidance_errors()
        return self._get_observation(), info

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        if self.waypoint_manager is None:
            self._last_waypoint_info = self._empty_waypoint_info()
            return 0.0, {'waypoints': self._last_waypoint_info}

        self._last_waypoint_info = self._update_waypoints()
        self._update_guidance_errors()

        clearance = self._compute_clearance()
        progress = self._last_waypoint_info.get('completion_ratio', 0.0)

        return progress, {
            'waypoints': self._last_waypoint_info,
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'current_waypoint_distance': self._current_waypoint_distance,
            'route_length': self._route_length,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        waypoint_info = task_step_info.get('waypoints', self._empty_waypoint_info())
        clearance = task_step_info.get('clearance', self._target_clearance)
        goal_distance = waypoint_info.get('goal_distance', 0.0)

        return {
            'progress': progress,
            'path_length': self._route_length,
            'cross_track_error': self._current_waypoint_distance,
            'current_waypoint_distance': self._current_waypoint_distance,
            'heading_error': self._heading_error,
            'pitch_error': self._pitch_error,
            'chi_error': self._heading_error / np.pi,
            'upsilon_error': self._pitch_error / np.pi,
            'reached_goal': waypoint_info.get('all_reached', False),
            'goal_distance': goal_distance,
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'clearance_error': abs(clearance - self._target_clearance),
            'waypoint_index': waypoint_info.get('current_waypoint', 0),
            'total_waypoints': waypoint_info.get('total_waypoints', len(self.waypoints) if self.waypoints is not None else 0),
        }

    def _get_observation(self) -> np.ndarray:
        from ..components.observation_utils import (
            normalize_current_velocity,
            normalize_heading_errors,
            normalize_vehicle_state,
        )

        obs_parts = []
        obs_parts.append(normalize_vehicle_state(self.vehicle))

        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))

        obs_parts.append(normalize_heading_errors(self._heading_error, self._pitch_error))
        obs_parts.append(self._get_terrain_profile())
        obs_parts.append(self._get_terrain_gradient())

        clearance = self._compute_clearance()
        clearance_error = (clearance - self._target_clearance) / max(self._target_clearance, 1e-6)
        obs_parts.append(np.array([np.clip(clearance_error, -1.0, 1.0)], dtype=np.float32))

        clearance_norm = clearance / self.MAX_CLEARANCE_NORM
        obs_parts.append(np.array([np.clip(clearance_norm, -1.0, 1.0)], dtype=np.float32))

        obs = np.concatenate(obs_parts).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        current_wp_idx = self.waypoint_manager.current_waypoint_index if self.waypoint_manager is not None else 0
        waypoint_just_passed = current_wp_idx > self._prev_waypoint_index

        if waypoint_just_passed:
            state_dict['waypoint_just_passed'] = True
            state_dict['waypoint_index'] = self._prev_waypoint_index
            state_dict['total_waypoints'] = len(self.waypoints) if self.waypoints is not None else 0
        else:
            state_dict['waypoint_just_passed'] = False

        self._prev_waypoint_index = current_wp_idx

        components = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        cfg = self._env_config
        enabled = cfg.rewards or list(components.keys())
        weights = cfg.reward_weights or {}

        reward = 0.0
        info: Dict[str, float] = {}
        for name, raw_val in components.items():
            info[f'raw_{name}'] = raw_val
            if name in enabled:
                weighted = raw_val * weights.get(name, 1.0)
                reward += weighted
                info[f'weighted_{name}'] = weighted

        info['total'] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        self.termination_tracker.set_step_count(self._step_count)

        if state_dict.get('reached_goal', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0.0),
                path_length=self._route_length,
                goal_distance=state_dict.get('goal_distance', 0.0),
            )
            return True

        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        self.termination_tracker.set_step_count(self._step_count)

        waypoint_distance = state_dict.get('current_waypoint_distance', 0.0)
        if self._step_count > 200 and waypoint_distance > self._max_waypoint_distance:
            self.termination_tracker._set_truncated(
                TerminationReason.CROSS_TRACK_EXCEEDED,
                waypoint_distance=waypoint_distance,
                max_allowed=self._max_waypoint_distance,
            )
            return True

        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_error > np.pi * 0.85:
            self.termination_tracker._set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error),
            )
            return True

        obstacle_collision = state_dict.get('collided', False)
        seafloor_collision = state_dict.get('seafloor_collision', False)
        if obstacle_collision or seafloor_collision:
            self._collision_count += 1
            if self._collision_count > self._max_collisions:
                reason = (
                    TerminationReason.COLLISION_OBSTACLE
                    if obstacle_collision
                    else TerminationReason.COLLISION_SEAFLOOR
                )
                self.termination_tracker._set_truncated(
                    reason,
                    collision_count=self._collision_count,
                )
                return True

        return self._check_base_truncation_v2()

    def _check_base_truncation_v2(self) -> bool:
        tracker = self.termination_tracker

        if self._step_count >= self._max_steps:
            tracker.check_step_limit(self._step_count, self._max_steps)
            return True

        if self._cumulative_reward < self._min_reward:
            tracker.check_reward_threshold(self._cumulative_reward, self._min_reward)
            return True

        max_roll = 1.31
        max_pitch = 1.48
        if hasattr(self, '_task_config') and self._task_config is not None:
            extra = getattr(self._task_config, 'extra', {}) or {}
            max_roll = extra.get('max_roll', max_roll)
            max_pitch = extra.get('max_pitch', max_pitch)

        roll = abs(self.vehicle.roll) if hasattr(self.vehicle, 'roll') else 0.0
        pitch = abs(self.vehicle.pitch) if hasattr(self.vehicle, 'pitch') else 0.0
        if roll > max_roll or pitch > max_pitch:
            tracker.check_attitude(roll, pitch, max_roll, max_pitch)
            return True

        return False

    def get_termination_reason(self) -> 'TerminationReason':
        return self.termination_tracker.reason

    def get_termination_info(self) -> Dict[str, Any]:
        return self.termination_tracker.get_termination_info().to_dict()

    def _update_waypoints(self) -> Dict[str, Any]:
        if self.waypoint_manager is None:
            return self._empty_waypoint_info()

        info = self.waypoint_manager.update(self.vehicle.position, path_progress=None)
        info['goal_distance'] = self.waypoint_manager.get_distance_to_goal(self.vehicle.position)

        target = self.waypoint_manager.get_current_waypoint()
        if target is None:
            self._current_waypoint_distance = 0.0
        else:
            self._current_waypoint_distance = float(np.linalg.norm(self.vehicle.position - target))

        info['current_waypoint_distance'] = self._current_waypoint_distance
        return info

    def _empty_waypoint_info(self) -> Dict[str, Any]:
        return {
            'current_waypoint': 0,
            'total_waypoints': 0,
            'all_reached': False,
            'goal_distance': 0.0,
            'completion_ratio': 0.0,
            'current_waypoint_distance': 0.0,
        }

    def _update_guidance_errors(self) -> None:
        target = None
        if self.waypoint_manager is not None:
            target = self.waypoint_manager.get_current_waypoint()

        if target is None and self.waypoints is not None and len(self.waypoints) > 0:
            target = self.waypoints[-1]

        if target is None:
            self._heading_error = 0.0
            self._pitch_error = 0.0
            self._current_waypoint_distance = 0.0
            return

        delta = np.asarray(target, dtype=float) - self.vehicle.position
        dist_xy = np.linalg.norm(delta[:2])
        dist = np.linalg.norm(delta)

        desired_heading = np.arctan2(delta[1], delta[0])
        desired_pitch = np.arctan2(delta[2], max(dist_xy, 1e-6))

        self._heading_error = float(ssa(self.vehicle.yaw - desired_heading))
        self._pitch_error = float(ssa(self.vehicle.pitch - desired_pitch))
        self._current_waypoint_distance = float(dist)

    def _compute_clearance(self) -> float:
        if self.terrain is None:
            return self._target_clearance
        x, y, z = self.vehicle.position
        seafloor_z = self.terrain.get_seafloor_z(x, y)
        return z - seafloor_z

    def _get_terrain_profile(self) -> np.ndarray:
        if self.terrain is None:
            return np.zeros(self.TERRAIN_PROFILE_N_POINTS, dtype=np.float32)

        x, y, z = self.vehicle.position
        heading = self.vehicle.heading
        distances = np.linspace(
            self.TERRAIN_PROFILE_MIN_DIST,
            self.TERRAIN_PROFILE_MAX_DIST,
            self.TERRAIN_PROFILE_N_POINTS,
        )

        profile = np.zeros(self.TERRAIN_PROFILE_N_POINTS, dtype=np.float32)
        cos_h, sin_h = np.cos(heading), np.sin(heading)

        for i, d in enumerate(distances):
            sample_x = x + d * cos_h
            sample_y = y + d * sin_h
            terrain_z = self.terrain.get_seafloor_z(sample_x, sample_y)
            relative_height = (terrain_z - z) / self.TERRAIN_PROFILE_NORM
            profile[i] = np.clip(relative_height, -1.0, 1.0)

        return profile

    def _get_terrain_gradient(self) -> np.ndarray:
        if self.terrain is None:
            return np.zeros(2, dtype=np.float32)

        x, y, _ = self.vehicle.position
        heading = self.vehicle.heading
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        dx = 2.0

        z_front = self.terrain.get_seafloor_z(x + dx * cos_h, y + dx * sin_h)
        z_back = self.terrain.get_seafloor_z(x - dx * cos_h, y - dx * sin_h)
        local_grad = (z_front - z_back) / (2 * dx)

        fwd_x = x + 10.0 * cos_h
        fwd_y = y + 10.0 * sin_h
        z_fwd_front = self.terrain.get_seafloor_z(fwd_x + dx * cos_h, fwd_y + dx * sin_h)
        z_fwd_back = self.terrain.get_seafloor_z(fwd_x - dx * cos_h, fwd_y - dx * sin_h)
        forward_grad = (z_fwd_front - z_fwd_back) / (2 * dx)

        return np.array([
            np.clip(local_grad / self.TERRAIN_GRADIENT_NORM, -1.0, 1.0),
            np.clip(forward_grad / self.TERRAIN_GRADIENT_NORM, -1.0, 1.0),
        ], dtype=np.float32)

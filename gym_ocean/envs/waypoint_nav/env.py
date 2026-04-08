"""
航点导航环境

任务目标：AUV 自主依次到达随机生成的 N 个 3D 航点。

与 PathFollowingEnv 的核心区别：
- 不走 QPMI 平滑路径，直接点到点导航
- 观测仅包含当前目标航点方向/距离 + 进度，不含路径误差
- 更适合作为纯导航能力的 benchmark

观测空间 (~17-20 维)：
    [0:9]   normalize_vehicle_state    速度+姿态+角速度
    [9:11]  wp_dir_xy                 当前航点 NED 方向
    [11]    wp_dist_norm              当前航点归一化距离
    [12:13] waypoint_progress         (当前索引/总数, 剩余/总数)
    [14:17] current_velocity          洋流速度（如启用）
    [17:20] energy_state              能量状态（如启用）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym

from ..base_env import BaseAUVEnv
from .rewards import WaypointNavReward
from ..components.observation import (
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_energy_state,
    FLS,
    FLSConfig,
    DVL,
    DVLConfig,
)


class WaypointNavEnv(BaseAUVEnv):
    """
    航点导航任务环境。

    AUV 依次到达 N 个随机生成的 3D 航点，全部到达即成功。

    配置文件：gym_ocean/config/waypoint_nav/default.yaml
    """

    task_name = 'waypoint_nav'
    _default_config_yaml = 'waypoint_nav/default'

    def __init__(self, env_config=None, *args, **kwargs):
        if env_config is None:
            try:
                from ...config import Config
                env_config = Config.from_yaml('waypoint_nav/default')
            except Exception:
                pass

        super().__init__(env_config=env_config, *args, **kwargs)

        cfg = self._env_config
        tc = self._task_config

        self._n_waypoints = tc.n_waypoints
        self._wp_threshold = tc.waypoint_threshold
        self._max_leg_distance = tc.max_leg_distance
        self._leg_distance_range = tuple(tc.leg_distance_range)
        self._depth_range = tuple(tc.depth_range)

        reward_configs = cfg.reward_configs
        self._enable_fls = getattr(tc, 'enable_fls', False)
        if self._enable_fls:
            self.fls = FLS(FLSConfig.obstacle_avoidance())
        else:
            self.fls = None
        self._sonar_ranges: Optional[np.ndarray] = None

        # DVL（可选）
        self._enable_dvl = getattr(tc, 'enable_dvl', False)
        if self._enable_dvl:
            dvl_raw = getattr(tc, 'dvl', None) or {}
            self.dvl = DVL(DVLConfig.from_dict(dvl_raw))
        else:
            self.dvl = None

        self.reward_model = WaypointNavReward(
            progress_cfg=reward_configs.get('progress', {}),
            waypoint_cfg=reward_configs.get('waypoint_bonus', {}),
            n_waypoints=self._n_waypoints,
            waypoint_threshold=self._wp_threshold,
            max_leg_distance=self._max_leg_distance,
        )

        obs_dim = 9 + 4 + 2
        if cfg.observe_current:
            obs_dim += 3
        if self.fls is not None:
            obs_dim += self.fls.n_beams
        if self.dvl is not None:
            obs_dim += self.dvl.observation_size
        if cfg.energy_enabled:
            obs_dim += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32,
        )

        # 任务状态
        self._waypoints: List[np.ndarray] = []
        self._current_wp_idx: int = 0
        self._all_reached: bool = False

    def _on_reset_complete(self) -> None:
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _initialize_vehicle_state(self) -> np.ndarray:
        """从第一个航点附近出发，朝向第二个航点。"""
        state = np.zeros(12)
        if self._waypoints:
            state[0:3] = self._waypoints[0].copy()
            if len(self._waypoints) > 1:
                delta = self._waypoints[1] - self._waypoints[0]
                if np.linalg.norm(delta[:2]) > 1e-3:
                    state[5] = float(np.arctan2(delta[1], delta[0]))
        else:
            state[0:3] = np.array([0.0, 0.0, -20.0])
        return state

    # ------------------------------------------------------------------
    # Episode Reset
    # ------------------------------------------------------------------

    def _task_reset(self) -> Dict[str, Any]:
        self._generate_obstacles()

        self._waypoints = self._generate_waypoints()
        self._current_wp_idx = 1
        self._all_reached = False
        self._sonar_ranges = None
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self.reward_model.reset()

        return {
            'task_name': self.task_name,
            'n_waypoints': len(self._waypoints),
            'waypoints': [wp.tolist() for wp in self._waypoints],
            'waypoint_threshold': self._wp_threshold,
        }

    def _generate_waypoints(self) -> List[np.ndarray]:
        """链式随机生成 N 个航点，每个在前一个的指定距离范围内。"""
        if self.bounds is not None:
            x_min, x_max = self.bounds.x_bounds
            y_min, y_max = self.bounds.y_bounds
        else:
            x_min, x_max = -200.0, 200.0
            y_min, y_max = -200.0, 200.0

        z_min, z_max = self._depth_range
        margin = 30.0
        waypoints = []

        # 起点
        start = np.array([
            self.np_random.uniform(x_min + margin, x_max - margin),
            self.np_random.uniform(y_min + margin, y_max - margin),
            self.np_random.uniform(z_min, z_max),
        ])
        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(start[0], start[1])
            start[2] = max(start[2], seafloor_z + 5.0)
        start[2] = np.clip(start[2], z_min, z_max)
        waypoints.append(start)

        # 追踪上一段腿的方位角，用于限制相邻转角
        incoming_azimuth: Optional[float] = None

        for _ in range(self._n_waypoints - 1):
            prev = waypoints[-1]
            wp = self._sample_next_waypoint(
                prev, x_min, x_max, y_min, y_max, z_min, z_max, margin,
                incoming_azimuth=incoming_azimuth,
            )
            waypoints.append(wp)
            # 更新本段腿方位角
            delta_xy = wp[:2] - prev[:2]
            if np.linalg.norm(delta_xy) > 1e-3:
                incoming_azimuth = float(np.arctan2(delta_xy[1], delta_xy[0]))

        return waypoints

    def _sample_next_waypoint(
        self, prev, x_min, x_max, y_min, y_max, z_min, z_max, margin,
        incoming_azimuth: Optional[float] = None,
    ) -> np.ndarray:
        """在 prev 附近的合法位置采样下一个航点。
        若提供 incoming_azimuth，则将转角限制在 ±120° 以内，避免近 180° 掉头。
        """
        lo, hi = self._leg_distance_range
        for _ in range(50):
            dist = self.np_random.uniform(lo, hi)
            if incoming_azimuth is not None:
                # 限制相对转角 ≤ 120°，排除后方扇区
                delta_az = self.np_random.uniform(-2 * np.pi / 3, 2 * np.pi / 3)
                azimuth = incoming_azimuth + delta_az
            else:
                azimuth = self.np_random.uniform(0, 2 * np.pi)
            pitch = self.np_random.uniform(-0.3, 0.3)

            dx = dist * np.cos(pitch) * np.cos(azimuth)
            dy = dist * np.cos(pitch) * np.sin(azimuth)
            dz = dist * np.sin(pitch)

            x = np.clip(prev[0] + dx, x_min + margin, x_max - margin)
            y = np.clip(prev[1] + dy, y_min + margin, y_max - margin)
            z = prev[2] + dz

            if self.terrain is not None:
                seafloor_z = self.terrain.get_seafloor_z(x, y)
                if z < seafloor_z + 5.0:
                    z = seafloor_z + 5.0
                if z > z_max:
                    continue
            z = np.clip(z, z_min, z_max)

            if x_min + margin <= x <= x_max - margin and y_min + margin <= y <= y_max - margin:
                return np.array([x, y, z])

        # 兜底
        return np.array([
            np.clip(prev[0], x_min + margin, x_max - margin),
            np.clip(prev[1], y_min + margin, y_max - margin),
            np.clip(prev[2], z_min, z_max),
        ])

    # ------------------------------------------------------------------
    # Step 逻辑
    # ------------------------------------------------------------------

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """检查是否到达当前目标航点，到达则推进索引。"""
        if self._all_reached or self._current_wp_idx >= len(self._waypoints):
            return 0.0, {
                'wp_distance': 0.0,
                'wp_just_reached': False,
                'all_reached': True,
                'current_wp_idx': self._current_wp_idx,
            }

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position, self.vehicle.attitude,
                self.terrain, self.obstacles, self.np_random,
            )

        target = self._waypoints[self._current_wp_idx]
        wp_distance = float(np.linalg.norm(self.vehicle.position - target))

        wp_just_reached = wp_distance <= self._wp_threshold
        if wp_just_reached:
            self._current_wp_idx += 1
            if self._current_wp_idx >= len(self._waypoints):
                self._all_reached = True

        return wp_distance, {
            'wp_distance': wp_distance,
            'wp_just_reached': wp_just_reached,
            'all_reached': self._all_reached,
            'current_wp_idx': self._current_wp_idx,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        pos = self.vehicle.position

        if not self._all_reached and self._current_wp_idx < len(self._waypoints):
            target = self._waypoints[self._current_wp_idx]
            delta = target - pos
            dist = float(np.linalg.norm(delta))
            wp_dir = delta / dist if dist > 1e-6 else np.zeros(3)
        else:
            dist = 0.0
            wp_dir = np.zeros(3)

        current_vel_ned = np.zeros(3)
        if self.current is not None:
            current_vel_ned = self.current.get_velocity(pos)

        vehicle_vel_ned = np.zeros(3)
        if hasattr(self.vehicle, 'velocity'):
            vehicle_vel_ned = np.array(self.vehicle.velocity[:3], dtype=float)

        return {
            **base_state,
            **task_step_info,
            'wp_direction': wp_dir,
            'current_velocity_ned': current_vel_ned,
            'vehicle_velocity_ned': vehicle_vel_ned,
            'progress': progress,
        }

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        obs_parts = []

        # 1. 载具状态（9维）
        obs_parts.append(normalize_vehicle_state(self.vehicle))

        # 2. 当前航点方向+距离（4维：3D 归一化方向 + 归一化距离）
        pos = self.vehicle.position
        if not self._all_reached and self._current_wp_idx < len(self._waypoints):
            target = self._waypoints[self._current_wp_idx]
            delta = target - pos
            dist = float(np.linalg.norm(delta))
            if dist > 1e-6:
                dir_3d = delta / dist  # 包含 Z 分量，给 agent 深度导引
            else:
                dir_3d = np.zeros(3)
            dist_norm = np.clip(dist / self._max_leg_distance, 0.0, 1.0)
        else:
            dir_3d = np.zeros(3)
            dist_norm = 0.0

        obs_parts.append(np.array([dir_3d[0], dir_3d[1], dir_3d[2], dist_norm], dtype=np.float32))

        # 3. 航点进度（2维）：完成比例 + 剩余比例
        n = len(self._waypoints)
        completed = min(self._current_wp_idx, n) / max(n, 1)
        remaining = 1.0 - completed
        obs_parts.append(np.array([completed, remaining], dtype=np.float32))

        # 4. FLS 声纳距离
        if self.fls is not None:
            if self._sonar_ranges is not None:
                obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
            else:
                obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        # 4.5 DVL 速度（+ 可选 altitude）
        if self.dvl is not None:
            obs_parts.append(self.dvl.to_observation(self.vehicle, self.terrain))

        # 5. 洋流速度（3维）
        if self._env_config.observe_current:
            if self.current is not None:
                current_velocity = self.current.get_velocity(pos)
            else:
                current_velocity = np.zeros(3)
            obs_parts.append(normalize_current_velocity(current_velocity))

        # 6. 能量状态（3维）
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))

        return np.concatenate(obs_parts).astype(np.float32)

    # ------------------------------------------------------------------
    # 奖励
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor,
        )

        reward_weights = self._env_config.reward_weights or {}
        enabled_rewards = set(self._env_config.rewards or [])

        total_reward = 0.0
        reward_info = {}

        for name, value in reward_components.items():
            if name in ('collision', 'success'):
                weight = reward_weights.get(name, 1.0)
            elif name not in enabled_rewards:
                weight = 0.0
            else:
                weight = reward_weights.get(name, 1.0)

            weighted = value * weight
            total_reward += weighted
            reward_info[f'r_{name}'] = weighted
            reward_info[f'r_{name}_raw'] = value

        reward_info.update(detail_info)
        reward_info['total'] = total_reward
        return total_reward, reward_info

    # ------------------------------------------------------------------
    # 终止/截断
    # ------------------------------------------------------------------

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self._all_reached

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        return self._check_base_truncation(state_dict)

    def get_termination_info(self) -> Dict[str, Any]:
        if self._all_reached:
            reason = 'success'
        elif self._step_count >= self._env_config.max_steps:
            reason = 'max_steps'
        else:
            reason = 'truncated'

        wp_dist = float('inf')
        if not self._all_reached and self._current_wp_idx < len(self._waypoints):
            wp_dist = float(np.linalg.norm(
                self.vehicle.position - self._waypoints[self._current_wp_idx]
            ))

        return {
            'reason': reason,
            'all_reached': self._all_reached,
            'waypoints_reached': min(self._current_wp_idx, len(self._waypoints)) - 1,
            'total_waypoints': len(self._waypoints),
            'current_wp_distance': wp_dist,
            'steps': self._step_count,
        }

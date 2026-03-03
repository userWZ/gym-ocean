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

import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import PathFollower, WaypointManager
from ..components.waypoint_generator import generate_terrain_following_waypoints
from ...environment.obstacles.generator import ObstacleGenerator
from ..components import TerminationTracker, TerminationReason
from .rewards import TerrainFollowingReward
from ...utils.QPMI import QPMI
from ...environment.terrain import TerrainPresets, Terrain
from ...config import BoundsConfig


class TerrainFollowingEnv(BaseAUVEnv):
    """
    地形跟踪环境 v2 - 继承 BaseAUVEnv。
    
    v2 改进:
    - 观测空间从 243 维降至 ~28 维
    - 移除无效声纳，新增前视地形剖面 + 地形梯度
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
    
    # 前视地形观测参数
    TERRAIN_PROFILE_N_POINTS = 10   # 采样点数
    TERRAIN_PROFILE_MIN_DIST = 5.0  # 最近采样距离 (m)
    TERRAIN_PROFILE_MAX_DIST = 50.0 # 最远采样距离 (m)
    TERRAIN_PROFILE_NORM = 50.0     # 归一化因子 (m)
    TERRAIN_GRADIENT_NORM = 1.0     # 梯度归一化因子
    MAX_CLEARANCE_NORM = 30.0       # 最大净空归一化 (m)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 任务参数 (从 TaskConfig 获取)
        cfg = self._env_config
        tc = self._task_config
        self._max_cross_track_error = tc.max_cross_track_error
        self._goal_threshold = tc.goal_threshold
        self._acceptance_radius = tc.waypoint_acceptance
        
        # 地形跟踪参数 (从 path 和 extra 获取)
        self._path_length = self._task_config.path.spread
        self._clearance_range = self._task_config.path.clearance_range
        self._target_clearance = np.mean(self._clearance_range)
        self._n_waypoints = self._task_config.path.n_waypoints
        
        # v2: 碰撞缓冲机制
        extra = getattr(self._task_config, 'extra', {}) or {}
        self._max_collisions = extra.get('max_collisions', 3)
        self._collision_count = 0
        self._collision_penalty = extra.get('collision_penalty', -20.0)
        
        # 终止原因追踪器
        self.termination_tracker = TerminationTracker(verbose=False)
        
        # 障碍物生成器
        self.obstacle_generator = ObstacleGenerator()
        
        # 导航组件
        from ..components.navigation import PathFollower
        self.path_follower = PathFollower(
            lookahead_distance=tc.lookahead_distance,
            cruise_speed=tc.cruise_speed,
            enable_speed_control=True
        )
        
        # 奖励模型 (v2)
        reward_configs = cfg.reward_configs
        tracking_cfg = reward_configs.get('tracking', {})
        clearance_cfg = reward_configs.get('clearance', {})
        obstacle_cfg = reward_configs.get('obstacle_avoidance', {})
        
        self.reward_model = TerrainFollowingReward(
            tracking_cfg=tracking_cfg,
            clearance_cfg=clearance_cfg,
            obstacle_cfg=obstacle_cfg,
            target_clearance=self._target_clearance,
            accept_rad=self._acceptance_radius,
        )
        
        # v2: 观测空间（移除声纳，新增地形剖面）
        import gymnasium as gym

        base_obs = 9  # 载具状态
        if cfg.observe_current:
            base_obs += 3  # 海流
        base_obs += 2  # 航向/俯仰误差
        base_obs += self.TERRAIN_PROFILE_N_POINTS  # 前视地形剖面 (10维)
        base_obs += 2  # 地形梯度 (当前 + 前方)
        base_obs += 1  # 净空误差
        base_obs += 1  # 绝对净空高度

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs,),
            dtype=np.float32,
        )
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0
        self._prev_waypoint_index = 0  # v2: 用于检测航点通过

    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 AUV 状态。
        
        在第一个航点附近随机化位置 (±5m xy, ±2m z)，
        初始朝向为路径方向 ± π/4 随机化。
        
        注：航点生成时已考虑 clearance_range，无需额外安全检查。
        """
        state = np.zeros(12)
        
        waypoints = None
        if self.path is not None and getattr(self.path, 'waypoints', None) is not None:
            waypoints = self.path.waypoints
        
        if waypoints is None or len(waypoints) == 0:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
            return state
        
        # 基础位置：第一个航点 + 随机偏移
        # 确保初始位置在 WP0 接受半径内（默认 5m）
        # 最大偏移: sqrt(3² + 3² + 1.5²) ≈ 4.5m < 5m
        base_pos = waypoints[0].copy()
        base_pos[0] += np.random.uniform(-3.0, 3.0)
        base_pos[1] += np.random.uniform(-3.0, 3.0)
        base_pos[2] += np.random.uniform(-1.5, 1.5)
        
        state[0:3] = base_pos
        
        # 初始朝向：路径方向 ± π/4 随机化
        if len(waypoints) > 1:
            delta = waypoints[1] - waypoints[0]
            path_heading = np.arctan2(delta[1], delta[0])
            state[5] = path_heading + np.random.uniform(-np.pi/4, np.pi/4)
        else:
            state[5] = np.random.uniform(-np.pi, np.pi)
        
        state[6] = 0.5
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """
        任务特定重置：生成贴地路径和障碍物。
        """
        # 1. 生成路径
        # 注意：TerrainFollowingEnv 必须依赖地形
        if self.terrain is None:
            # 如果 BaseAUVEnv 没有生成地形（例如使用了空配置），这里应该报错或生成默认地形
            # 假设 BaseAUVEnv 已经根据 EnvironsConfig 生成了地形
            pass

        waypoints = generate_terrain_following_waypoints(
            terrain=self.terrain,
            n_waypoints=self._n_waypoints,
            spread=self._path_length,
            clearance_range=self._clearance_range,
            y_amplitude=self._task_config.path.y_amplitude,
            randomness=self._task_config.path.randomness,
            seed=None,  # 随机种子已经在 BaseAUVEnv 设置了全局 np.random
        )
        self.path = QPMI(waypoints)
        
        # 2. 生成障碍物
        obs_cfg = self._task_config.obstacles
        if obs_cfg.count is not None and obs_cfg.count > 0 or obs_cfg.preset != 'none':
            self.obstacles = self.obstacle_generator.generate(
                obs_cfg,
                path=self.path,
                waypoints=waypoints,
                bounds=self.bounds,
                terrain=self.terrain
            )
        
        # 3. 设置航点管理器
        self.waypoint_manager = WaypointManager(
            waypoints,
            acceptance_radius=self._acceptance_radius
        )
        
        self._last_waypoint_info = self._empty_waypoint_info()
        self._last_progress = 0.0
        self._prev_waypoint_index = 0  # v2: 重置航点通过追踪
        self._collision_count = 0      # v2: 重置碰撞计数
        
        if self.reward_model is not None:
            self.reward_model.reset()
            
        self.termination_tracker.reset()
        
        return {
            'task_name': self.task_name,
            'n_waypoints': self._n_waypoints,
            'path_length': self.path.length if self.path else 0.0,
            'target_clearance': self._target_clearance
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
         _, info = super().reset(seed=seed, options=options)
         # 更新一次内部状态以获得正确的初始观测
         self._update_internal_state()
         return self._get_observation(), info

    def _update_internal_state(self) -> None:
        """根据当前 Vehicle 位置更新 PathFollower 和航点状态。"""
        if self.path is None:
            return

        current_waypoint = (
            self.waypoint_manager.current_waypoint_index
            if self.waypoint_manager is not None else 0
        )
        progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress
        )


    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """执行地形跟踪任务步骤。"""
        if self.path is None:
            self._last_waypoint_info = self._empty_waypoint_info()
            return 0.0, {'waypoints': self._last_waypoint_info}

        current_waypoint = (
            self.waypoint_manager.current_waypoint_index
            if self.waypoint_manager is not None else 0
        )
        progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress
        )

        self._last_waypoint_info = self._update_waypoints(progress)
        
        # 计算与海底的距离
        clearance = self._compute_clearance()
        
        return progress, {
            'waypoints': self._last_waypoint_info,
            'clearance': clearance,
            'target_clearance': self._target_clearance,
            'cross_track_error': self.path_follower.cross_track_error,
            'clearance_error': abs(clearance - self._target_clearance),
            'path_length': self.path.length if self.path is not None else 1.0,
        }

    def _compute_clearance(self) -> float:
        """计算当前与海底的距离。"""
        if self.terrain is None:
            return self._target_clearance
        
        x, y, z = self.vehicle.position
        seafloor_z = self.terrain.get_seafloor_z(x, y)
        return z - seafloor_z  # z 在 NED 坐标系中为负，seafloor_z 也为负

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        tracking = self.path_follower.get_normalized_errors()
        waypoint_info = task_step_info.get('waypoints', self._empty_waypoint_info())
        clearance = task_step_info.get('clearance', self._target_clearance)

        return {
            'progress': progress,
            'path_length': self.path.length if self.path is not None else 1.0,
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
        """
        构建 v2 观测向量（28 维），包含前视地形信息。
        
        v2 变更：移除 225 维声纳 + 3 维能量，新增 10 维地形剖面 + 2 维梯度 + 1 维绝对净空。
        """
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_heading_errors,
        )
        
        obs_parts = []
        
        # 1. 载具状态 (9维)
        obs_parts.append(normalize_vehicle_state(self.vehicle))
        
        # 2. 海流速度 (3维，如果启用)
        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))
        
        # 3. 航向误差 (2维)
        chi_error = getattr(self.path_follower, 'heading_error', 0.0)
        upsilon_error = getattr(self.path_follower, 'pitch_error', 0.0)
        obs_parts.append(normalize_heading_errors(chi_error, upsilon_error))
        
        # 4. 前视地形剖面 (10维) - v2 新增，替代声纳
        obs_parts.append(self._get_terrain_profile())
        
        # 5. 地形梯度 (2维) - v2 新增
        obs_parts.append(self._get_terrain_gradient())
        
        # 6. 净空误差 (1维)
        clearance = self._compute_clearance()
        clearance_error = (clearance - self._target_clearance) / self._target_clearance
        obs_parts.append(np.array([np.clip(clearance_error, -1.0, 1.0)], dtype=np.float32))
        
        # 7. 绝对净空高度 (1维) - v2 新增
        clearance_norm = clearance / self.MAX_CLEARANCE_NORM
        obs_parts.append(np.array([np.clip(clearance_norm, -1.0, 1.0)], dtype=np.float32))
        
        return np.concatenate(obs_parts).astype(np.float32)

    def _get_terrain_profile(self) -> np.ndarray:
        """
        计算前视地形剖面（10 维）。
        
        沿 AUV 当前航向前方等距采样 10 个点的地形高度差：
            terrain_relative = (terrain_z_at_point - auv_z) / norm_factor
        
        正值表示地形高于 AUV（危险），负值表示在下方（安全）。
        """
        if self.terrain is None:
            return np.zeros(self.TERRAIN_PROFILE_N_POINTS, dtype=np.float32)
        
        x, y, z = self.vehicle.position
        heading = self.vehicle.heading
        
        # 前方采样距离：5m, 10m, 15m, ..., 50m
        distances = np.linspace(
            self.TERRAIN_PROFILE_MIN_DIST,
            self.TERRAIN_PROFILE_MAX_DIST,
            self.TERRAIN_PROFILE_N_POINTS
        )
        
        profile = np.zeros(self.TERRAIN_PROFILE_N_POINTS, dtype=np.float32)
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        
        for i, d in enumerate(distances):
            sample_x = x + d * cos_h
            sample_y = y + d * sin_h
            terrain_z = self.terrain.get_seafloor_z(sample_x, sample_y)
            # 地形 z 相对于 AUV z 的差值，归一化
            relative_height = (terrain_z - z) / self.TERRAIN_PROFILE_NORM
            profile[i] = np.clip(relative_height, -1.0, 1.0)
        
        return profile

    def _get_terrain_gradient(self) -> np.ndarray:
        """
        计算地形梯度观测（2 维）。
        
        - local_gradient: AUV 当前位置处的地形 z 轴梯度（前后差分）
        - forward_gradient: 前方 10m 处的地形梯度
        
        正值表示上坡，负值表示下坡。
        """
        if self.terrain is None:
            return np.zeros(2, dtype=np.float32)
        
        x, y, z = self.vehicle.position
        heading = self.vehicle.heading
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        
        dx = 2.0  # 差分步长 (m)
        
        # 当前位置梯度（沿航向的地形变化率）
        z_front = self.terrain.get_seafloor_z(x + dx * cos_h, y + dx * sin_h)
        z_back = self.terrain.get_seafloor_z(x - dx * cos_h, y - dx * sin_h)
        local_grad = (z_front - z_back) / (2 * dx)
        
        # 前方 10m 处的梯度
        fwd_x = x + 10.0 * cos_h
        fwd_y = y + 10.0 * sin_h
        z_fwd_front = self.terrain.get_seafloor_z(fwd_x + dx * cos_h, fwd_y + dx * sin_h)
        z_fwd_back = self.terrain.get_seafloor_z(fwd_x - dx * cos_h, fwd_y - dx * sin_h)
        forward_grad = (z_fwd_front - z_fwd_back) / (2 * dx)
        
        return np.array([
            np.clip(local_grad / self.TERRAIN_GRADIENT_NORM, -1.0, 1.0),
            np.clip(forward_grad / self.TERRAIN_GRADIENT_NORM, -1.0, 1.0),
        ], dtype=np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励 v2（含航点通过奖励）。"""
        # 检测航点通过事件
        current_wp_idx = 0
        if self.waypoint_manager is not None:
            current_wp_idx = self.waypoint_manager.current_waypoint_index
        
        waypoint_just_passed = current_wp_idx > self._prev_waypoint_index
        if waypoint_just_passed:
            n_waypoints = self._n_waypoints
            state_dict['waypoint_just_passed'] = True
            state_dict['waypoint_index'] = self._prev_waypoint_index
            state_dict['total_waypoints'] = n_waypoints
        else:
            state_dict['waypoint_just_passed'] = False
        self._prev_waypoint_index = current_wp_idx
        
        components = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor
        )

        cfg = self._env_config
        enabled = cfg.rewards or list(components.keys())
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
        
        # 方式1: 航点管理器判断（依赖 progress）
        if state_dict.get('reached_goal', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=state_dict.get('goal_distance', 0)
            )
            return True
        
        # 方式2: 直接检查到终点的距离（避免 progress 计算问题）
        goal_distance = state_dict.get('goal_distance', float('inf'))
        if goal_distance < self._goal_threshold:
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=goal_distance
            )
            return True
        
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """
        检查是否失败截断 (v2: 碰撞缓冲 + 放宽条件)。
        
        v2 改进:
        - 碰撞不再立即终止，允许 max_collisions 次碰撞
        - 航向偏离阈值放宽到 135°
        - min_reward 终止由配置控制（建议禁用）
        """
        self.termination_tracker.set_step_count(self._step_count)
        
        # 1. 路径偏离过大（横向误差）
        if self.termination_tracker.check_path_deviation(
            state_dict, 
            max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        # 2. 航向误差过大（v2: 放宽到 135°）
        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 200 and heading_error > np.pi * 0.75:  # 135°
            self.termination_tracker._set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error)
            )
            return True
        
        # 3. v2 碰撞缓冲：碰撞不再立即终止
        obstacle_collision = state_dict.get('collided', False)
        seafloor_collision = state_dict.get('seafloor_collision', False)
        if obstacle_collision or seafloor_collision:
            self._collision_count += 1
            if self._collision_count > self._max_collisions:
                reason = (TerminationReason.COLLISION_OBSTACLE 
                         if obstacle_collision 
                         else TerminationReason.COLLISION_SEAFLOOR)
                self.termination_tracker._set_truncated(
                    reason,
                    collision_count=self._collision_count
                )
                return True
            # 未达上限，不终止但记录碰撞
        
        # 4. 基础截断条件（步数、奖励、姿态 — 碰撞由上面处理）
        return self._check_base_truncation_v2(state_dict)

    def _check_base_truncation_v2(self, state_dict: Dict[str, Any]) -> bool:
        """
        v2 基础截断：不检查碰撞（已在上面处理），放宽姿态限制。
        """
        tracker = self.termination_tracker
        
        # 1. 步数超限
        if self._step_count >= self._max_steps:
            tracker.check_step_limit(self._step_count, self._max_steps)
            return True
        
        # 2. 累积奖励过低（v2 建议设置极低值或禁用）
        if self._cumulative_reward < self._min_reward:
            tracker.check_reward_threshold(self._cumulative_reward, self._min_reward)
            return True
        
        # 3. 姿态超限（v2: 放宽到 roll 75°, pitch 85°）
        max_roll = 1.31   # ~75°
        max_pitch = 1.48  # ~85°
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
        """获取当前终止原因。"""
        return self.termination_tracker.reason

    def get_termination_info(self) -> Dict[str, Any]:
        """获取详细的终止信息。"""
        return self.termination_tracker.get_termination_info().to_dict()

    def _update_waypoints(self, progress: float) -> Dict[str, Any]:
        """推进航路点管理器并返回当前航路点信息。"""
        if self.waypoint_manager is not None:
            info = self.waypoint_manager.update(self.vehicle.position, progress)
            info['goal_distance'] = self.waypoint_manager.get_distance_to_goal(self.vehicle.position)
            return info
        return self._empty_waypoint_info()

    def _empty_waypoint_info(self) -> Dict[str, Any]:
        """空航路点信息占位。"""
        return {'current_waypoint': 0, 'total_waypoints': 0, 'all_reached': False, 'goal_distance': 0.0}

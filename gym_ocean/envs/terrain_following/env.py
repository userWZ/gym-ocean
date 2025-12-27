"""
地形跟踪环境。

目标：在复杂海底地形上方保持目标高度并跟踪路径。
成功：到达最后一个航路点。
失败：碰撞海底或路径偏离过大。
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
    地形跟踪环境 - 继承 BaseAUVEnv。
    
    与 PathFollowingEnv 的区别:
    - 不使用 EnvironsGenerator/EnvironsConfig
    - 自己生成简单的地形和贴地路径
    - 路径始终从原点开始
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
        
        # 奖励模型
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
        
        # 观测空间
        import gymnasium as gym
        sonar_cfg = cfg.sonar
        if getattr(sonar_cfg, "downsample", False):
            sonar_size = sonar_cfg.downsampled_size[0] * sonar_cfg.downsampled_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        base_obs = 9  # 载具状态
        if cfg.observe_current:
            base_obs += 3  # 海流
        base_obs += 2  # 航向/俯仰误差
        base_obs += sonar_size  # 声纳
        if cfg.energy_enabled:
            base_obs += 3  # 能量
        base_obs += 1  # 地形净空误差

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs,),
            dtype=np.float32,
        )
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0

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
        base_pos = waypoints[0].copy()
        base_pos[0] += np.random.uniform(-5.0, 5.0)
        base_pos[1] += np.random.uniform(-5.0, 5.0)
        base_pos[2] += np.random.uniform(-2.0, 2.0)
        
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
            lateral_variation=0.2,
            complexity='simple',
            seed=None, # 随机种子已经在 BaseAUVEnv 设置了全局 np.random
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
        
        # 重置进度停滞检测
        self._stagnation_counter = 0
        self._last_check_progress = 0.0
        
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
        """构建观测向量，包含地形净空信息。"""
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_heading_errors,
            normalize_energy_state,
            process_sonar,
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
        
        # 4. 声纳观测
        sensor_readings = self.sensor_system.get_sensor_readings()
        sonar_cfg = self._env_config.sonar
        obs_parts.append(process_sonar(
            sensor_readings,
            downsample=sonar_cfg.downsample,
            target_size=tuple(sonar_cfg.downsampled_size)
        ))
        
        # 5. 能量状态 (3维，如果启用)
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))
        
        # 6. 任务特定：地形净空误差 (1维)
        clearance = self._compute_clearance()
        clearance_error = (clearance - self._target_clearance) / 10.0
        obs_parts.append(np.array([np.clip(clearance_error, -1.0, 1.0)], dtype=np.float32))
        
        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算地形跟踪奖励。"""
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
        
        if state_dict.get('reached_goal', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=state_dict.get('goal_distance', 0)
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """检查是否失败截断。"""
        self.termination_tracker.set_step_count(self._step_count)
        
        # 1. 海底碰撞（clearance 太小）
        clearance = state_dict.get('clearance', self._target_clearance)
        if clearance < 2.0:  # 小于 2 米视为碰撞
            self.termination_tracker._set_truncated(
                TerminationReason.COLLISION_SEAFLOOR,
                clearance=clearance
            )
            return True
        
        # 2. 路径偏离过大（横向误差）
        if self.termination_tracker.check_path_deviation(
            state_dict, 
            max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        # 3. 航向误差过大（检测反向行驶）
        # 只在热身期后检查（前 100 步允许 AUV 调整方向）
        heading_error = abs(state_dict.get('heading_error', 0.0))
        if self._step_count > 100 and heading_error > np.pi * 0.6:  # 大于 108° 视为方向错误
            self.termination_tracker._set_truncated(
                TerminationReason.HEADING_DEVIATION,
                heading_error=np.degrees(heading_error)
            )
            return True
        
        # 4. 进度停滞检测（连续 N 步进度未增加）
        progress = state_dict.get('progress', 0.0)
        if not hasattr(self, '_stagnation_counter'):
            self._stagnation_counter = 0
            self._last_check_progress = 0.0
        
        if progress <= self._last_check_progress + 0.001:  # 进度几乎没有增加
            self._stagnation_counter += 1
        else:
            self._stagnation_counter = 0
            self._last_check_progress = progress
        
        if self._stagnation_counter > 200:  # 连续 200 步（20 秒）无进展
            self.termination_tracker._set_truncated(
                TerminationReason.PROGRESS_STALLED,
                progress=progress,
                stagnation_steps=self._stagnation_counter
            )
            return True
        
        # 5. 步数超限
        if self.termination_tracker.check_step_limit(self._step_count, self._max_steps):
            return True
        
        # 6. 累积奖励过低
        if self.termination_tracker.check_reward_threshold(
            self._cumulative_reward, 
            self._min_reward
        ):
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

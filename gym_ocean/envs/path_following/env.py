"""
路径跟踪环境。

目标：跟踪预定义路径并到达目标点。
成功：到达最后一个航路点。
失败：碰撞或路径偏离过大。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components.navigation import WaypointManager
from .rewards import PathFollowingReward
from ..components import TerminationTracker, TerminationReason
from ..components import TerminationTracker, TerminationReason
from ..components.navigation import PathFollower
from ..components.path_generator import PathGenerator
from ...environment.obstacles.generator import ObstacleGenerator

class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境。
    
    奖励组件（PathFollowingReward.compute 返回）:
        - tracking: 路径跟踪奖励（cross_track + heading + pitch + progress）
        - obstacle_avoidance: 基于声纳的避障惩罚
        - roll_stability: 姿态稳定性惩罚
        - smoothness: 动作平滑度惩罚
        - energy: 能耗惩罚/效率奖励
        - completion: 到达终点奖励（默认不启用）
    
    终止原因追踪:
        通过 termination_tracker 追踪任务终止的具体原因，
        可在 info['termination'] 中获取详细信息。
    
    配置示例见 config/path_following/default.yaml
    """

    task_name = 'path_following'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 任务参数 (从 TaskConfig 获取)
        cfg = self._env_config
        tc = self._task_config
        self._max_cross_track_error = tc.max_cross_track_error
        self._goal_threshold = tc.goal_threshold
        self._acceptance_radius = tc.waypoint_acceptance
        
        # 终止原因追踪器
        self.termination_tracker = TerminationTracker(verbose=False)
        
        # 导航组件
        self.path_follower = PathFollower(
            lookahead_distance=tc.lookahead_distance,
            cruise_speed=tc.cruise_speed,
            enable_speed_control=True
        )

        # 生成器组件
        self.path_generator = PathGenerator()
        self.obstacle_generator = ObstacleGenerator()
        
        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = PathFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            accept_rad=self._acceptance_radius,
        )
        
        # 观测空间：路径跟踪任务使用统一的观测构成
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
        初始化 AUV 到路径起点附近，朝向随机。
        
        位置在第一个航点附近随机化 (±5m)，深度受地形约束。
        如果初始位置不安全，会尝试寻找附近的安全位置。
        """
        state = np.zeros(12)
        
        if self.waypoints is not None and len(self.waypoints) > 0:
            # 基础位置：第一个航点
            base_pos = self.waypoints[0].copy()
            
            # 在起点附近随机化 (±5m 在 xy 平面)
            offset = np.random.uniform(-5.0, 5.0, 2)
            base_pos[0] += offset[0]
            base_pos[1] += offset[1]
            
            # z 方向可以有小的随机偏移
            base_pos[2] += np.random.uniform(-2.0, 2.0)
            
            # 约束深度在安全范围内
            min_clearance = 3.0  # 最小离地高度
            surface_margin = 2.0  # 最小离水面距离
            
            if self.bounds is not None:
                z_min, z_max = self.bounds.operational_z_range
            else:
                z_min, z_max = -100.0, -2.0
            
            # 如果有地形，确保不与海底碰撞，并寻找安全位置
            if self.terrain is not None:
                max_attempts = 20
                best_pos = base_pos.copy()
                best_clearance = -float('inf')
                
                for attempt in range(max_attempts):
                    if attempt > 0:
                        # 在第一个航点附近重新采样
                        search_radius = 5.0 + attempt * 2.0
                        base_pos[0] = self.waypoints[0, 0] + np.random.uniform(-search_radius, search_radius)
                        base_pos[1] = self.waypoints[0, 1] + np.random.uniform(-search_radius, search_radius)
                        
                        # 确保在边界内
                        if self.bounds is not None:
                            base_pos[0] = np.clip(base_pos[0], self.bounds.x_min + 5, self.bounds.x_max - 5)
                            base_pos[1] = np.clip(base_pos[1], self.bounds.y_min + 5, self.bounds.y_max - 5)
                    
                    seafloor_z = self.terrain.get_seafloor_z(base_pos[0], base_pos[1])
                    safe_z_min = seafloor_z + min_clearance
                    safe_z_max = z_max - surface_margin
                    
                    # 检查是否有足够的安全空间
                    if safe_z_min <= safe_z_max:
                        # 找到安全位置
                        base_pos[2] = np.clip(base_pos[2], safe_z_min, safe_z_max)
                        best_pos = base_pos.copy()
                        break
                    else:
                        # 记录当前位置的离地间隙（用于选择最佳失败位置）
                        current_clearance = safe_z_max - seafloor_z
                        if current_clearance > best_clearance:
                            best_clearance = current_clearance
                            best_pos = base_pos.copy()
                            best_pos[2] = safe_z_max  # 尽可能高
                
                base_pos = best_pos
            else:
                base_pos[2] = np.clip(base_pos[2], z_min, z_max)
            
            state[0:3] = base_pos
            
            # 随机朝向
            state[5] = np.random.uniform(-np.pi, np.pi)  # yaw
            
            # 初始前向速度
            state[6] = 0.5
        else:
            # 默认位置
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
        
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """
        重置路径跟踪任务状态。
        
        在此处生成路径和任务相关的障碍物。
        """
        # 1. 生成路径 (使用已有的地形和边界)
        path_cfg = self._task_config.path
        if path_cfg.type != 'none':
            self.path, self.waypoints = self.path_generator.generate(
                path_cfg,
                self.terrain,
                self.bounds
            )
        else:
            self.path, self.waypoints = None, None

        # 2. 生成障碍物 (使用任务配置)
        obs_cfg = self._task_config.obstacles
        if obs_cfg.count is not None and obs_cfg.count > 0 or obs_cfg.preset != 'none':
             self.obstacles = self.obstacle_generator.generate(
                obs_cfg,
                path=self.path,
                waypoints=self.waypoints,
                bounds=self.bounds,
                terrain=self.terrain
             )

        self._validate_task_setup()
        self.path_follower.reset()
        if self.path is not None and hasattr(self.path, 'waypoints'):
            self.waypoint_manager = WaypointManager(
                self.path.waypoints,
                acceptance_radius=self._acceptance_radius
            )
        else:
            self.waypoint_manager = None
        self._last_waypoint_info = self._empty_waypoint_info()
        self._last_progress = 0.0
        if hasattr(self, 'reward_model'):
            self.reward_model.reset()
        
        # 重置终止追踪器
        self.termination_tracker.reset()

        return {
            'task_name': self.task_name,
            'path_length': self.path.length if self.path is not None else 0.0,
            'max_cross_track_error': self._max_cross_track_error,
            'goal_threshold': self._goal_threshold,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        _, info = super().reset(seed=seed, options=options)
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

        self._last_waypoint_info = self._update_waypoints(progress)

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        执行路径跟踪任务步骤：
        - 计算沿路径的进度参数 u（0~path_length）
        - 更新纯跟踪控制器获取偏航/俯仰误差
        - 更新航路点状态（已达/剩余距离）
        """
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
        return progress, {'waypoints': self._last_waypoint_info}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        tracking = self.path_follower.get_normalized_errors()
        waypoint_info = task_step_info.get('waypoints', self._empty_waypoint_info())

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
        }

    def _get_observation(self) -> np.ndarray:
        """构建观测向量。"""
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
        
        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励（委托 PathFollowingReward）。"""
        components = self.reward_model.compute(state_dict, action, energy_monitor=self.energy_monitor)

        # 从配置读取启用的组件和权重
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
        """检查是否成功完成任务"""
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
        """
        检查是否失败截断，并记录详细失败原因。
        
        失败原因可通过 self.termination_tracker.get_termination_info() 获取。
        """
        self.termination_tracker.set_step_count(self._step_count)
        
        # 1. 障碍物碰撞
        if self.termination_tracker.check_collision(state_dict):
            return True
        
        # 2. 路径偏离过大
        if self.termination_tracker.check_path_deviation(
            state_dict, 
            max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        # 3. 涡流危险区域检查
        if self.current is not None:
            # 从配置中获取涡流安全距离比例，默认 0.3（不能进入 30% 半径内）
            vortex_min_ratio = self._task_config.extra.get('vortex_min_distance_ratio', 0.3)
            if self.termination_tracker.check_vortex_proximity(
                self.vehicle.position,
                self.current,
                min_distance_ratio=vortex_min_ratio
            ):
                return True
        
        # 4. 步数超限
        if self.termination_tracker.check_step_limit(self._step_count, self._max_steps):
            return True
        
        # 5. 累积奖励过低
        if self.termination_tracker.check_reward_threshold(
            self._cumulative_reward, 
            self._min_reward
        ):
            return True
        
        return False
    
    def get_termination_reason(self) -> 'TerminationReason':
        """获取当前终止原因"""
        return self.termination_tracker.reason
    
    def get_termination_info(self) -> Dict[str, Any]:
        """
        获取详细的终止信息
        
        Returns:
            包含以下字段的字典:
            - reason: 终止原因 (str)
            - reason_category: 原因类别 (success/collision/deviation/resource/other)
            - terminated: 是否成功终止
            - truncated: 是否失败截断
            - success: 是否成功
            - step_count: 终止时的步数
            - details: 详细信息字典
        """
        return self.termination_tracker.get_termination_info().to_dict()

    def _update_waypoints(self, progress: float) -> Dict[str, Any]:
        """推进航路点管理器并返回当前航路点信息。"""
        if self.waypoint_manager is not None:
            info = self.waypoint_manager.update(self.vehicle.position, progress)
            info['goal_distance'] = self.waypoint_manager.get_distance_to_goal(self.vehicle.position)
            return info
        return self._empty_waypoint_info()

    def _empty_waypoint_info(self) -> Dict[str, Any]:
        """空航路点信息占位，避免 None 判定分支。"""
        return {'current_waypoint': 0, 'total_waypoints': 0, 'all_reached': False, 'goal_distance': 0.0}

    def _validate_task_setup(self) -> None:
        """在 reset 时校验路径与航点约束，确保任务可运行。"""
        if self.path is None:
            raise ValueError("PathFollowingEnv requires a generated path, got None. Check task_config.path config.")

        waypoints = getattr(self.path, 'waypoints', None)
        if waypoints is None:
            raise ValueError("PathFollowingEnv requires path.waypoints to be available.")

        if len(waypoints) < 2:
            raise ValueError(f"At least 2 waypoints are required, got {len(waypoints)}")

        if not np.isfinite(waypoints).all():
            raise ValueError("Waypoints contain non-finite values.")

        # 确保航点在安全水柱范围内，避免出水或撞底
        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            z_vals = waypoints[:, 2]
            if (z_vals < z_min).any() or (z_vals > z_max).any():
                raise ValueError(
                    f"Waypoints z out of operational range [{z_min}, {z_max}]. "
                    f"Observed range [{z_vals.min()}, {z_vals.max()}]."
                )

        # 校验航点不与地形碰撞
        if self.terrain is not None:
            min_clearance = 3.0  # 最小离地高度
            for i, wp in enumerate(waypoints):
                seafloor_z = self.terrain.get_seafloor_z(wp[0], wp[1])
                clearance = wp[2] - seafloor_z
                if clearance < min_clearance:
                    raise ValueError(
                        f"Waypoint {i} at ({wp[0]:.1f}, {wp[1]:.1f}, {wp[2]:.1f}) "
                        f"is too close to terrain (seafloor_z={seafloor_z:.1f}, clearance={clearance:.1f}m). "
                        f"Minimum clearance required: {min_clearance}m."
                    )

        # 禁止零长度路径段，避免后续方向角计算失败
        segment_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        if (segment_lengths <= 0).any():
            raise ValueError("Waypoints must not contain zero-length segments.")

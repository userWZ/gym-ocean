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
from ..path_following.navigation import WaypointManager
from ...environment.path import generate_terrain_following_waypoints
from ..components import TerminationTracker, TerminationReason
from .rewards import TerrainFollowingReward
from ...utils.QPMI import QPMI
from ...environment.terrain import TerrainPresets, Terrain
from ...config import BoundsConfig


class TerrainFollowingEnv(BaseAUVEnv):
    """
    地形跟踪环境 - 继承 BaseAUVEnv。
    
    与 PathFollowingEnv 的区别:
    - 不使用 WorldGenerator/WorldConfig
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
        
        # 任务参数
        cfg = self._env_config
        task_cfg = cfg.task_config
        self._max_cross_track_error = task_cfg.get('max_cross_track_error', 15.0)
        self._goal_threshold = task_cfg.get('goal_threshold', 5.0)
        self._acceptance_radius = cfg.navigation.waypoint_acceptance
        
        # 地形跟踪参数
        self._terrain_preset = task_cfg.get('terrain_preset', 'flat')
        self._n_waypoints = task_cfg.get('n_waypoints', 5)
        self._path_length = task_cfg.get('path_length', 60.0)
        self._clearance_range = task_cfg.get('clearance_range', (8.0, 12.0))
        self._target_clearance = np.mean(self._clearance_range)
        
        # 终止原因追踪器
        self.termination_tracker = TerminationTracker(verbose=False)
        
        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = TerrainFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            clearance_cfg=reward_configs.get('clearance', {}),
            target_clearance=self._target_clearance,
            accept_rad=self._acceptance_radius,
        )
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境：自己生成地形和路径，不依赖 WorldGenerator。
        """
        if seed is not None:
            np.random.seed(seed)
            self.action_space.seed(seed)
            self.observation_space.seed(seed)

        # 1. 生成地形
        self.terrain = self._generate_terrain()
        
        # 2. 生成贴地路径（始终从原点开始）
        waypoints = generate_terrain_following_waypoints(
            terrain=self.terrain,
            n_waypoints=self._n_waypoints,
            spread=self._path_length,
            clearance_range=self._clearance_range,
            lateral_variation=0.2,
            complexity='simple',
            seed=seed,
        )
        self.path = QPMI(waypoints)
        
        # 3. 计算边界
        self.bounds = self._compute_bounds(waypoints)
        
        # 4. 初始化车辆于第一个航点
        initial_state = self._make_initial_state(waypoints)
        self.vehicle.reset(initial_state)
        
        # 5. 不设置障碍物和海流（简化）
        self.obstacles = []
        self.current = None
        
        # 6. 重置内部状态
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._last_action = None
        self._episode_count += 1
        self.current_time = 0.0
        
        self.path_follower.reset()
        self.trajectory_tracker.reset()
        
        if self.thrust_controller is not None:
            self.thrust_controller.reset()
        
        # 任务特定重置
        task_info = self._task_reset()
        
        if self.energy_monitor:
            self.energy_monitor.reset()
        self.observation_manager.reset()
        
        observation = self._get_observation(np.zeros(6))
        
        # 延迟初始化渲染器
        if self._render_mode_pending is not None and self.renderer is None:
            self._initialize_renderer()
        
        if self.renderer is not None:
            self.renderer.reset()
        
        info = {
            'task': task_info,
            'world': {
                'path_type': 'terrain_following',
                'terrain_preset': self._terrain_preset,
                'n_waypoints': self._n_waypoints,
                'path_length': self._path_length,
            },
            'bounds': self.bounds.to_dict() if self.bounds else None,
        }
        return observation, info

    def _generate_terrain(self) -> Terrain:
        """根据预设生成地形。"""
        preset = self._terrain_preset
        
        # 计算地形边界（基于路径长度）
        x_bounds = (-20, self._path_length + 50)
        y_bounds = (-50, 50)
        
        if preset == 'flat':
            return TerrainPresets.flat(x_bounds, y_bounds, seafloor_z=-50.0)
        elif preset == 'slope':
            return Terrain.generate_slope(
                x_bounds, y_bounds,
                shallow_z=-30.0,
                deep_z=-60.0,
                direction='east'
            )
        elif preset == 'rocky':
            terrain = TerrainPresets.flat(x_bounds, y_bounds, seafloor_z=-50.0)
            from ...environment.terrain.generator import TerrainGenerator as TGen
            return (
                TGen(terrain)
                .add_fractal(scale=5, octaves=3)
                .add_noise(amplitude=3, smoothness=2)
                .build()
            )
        else:
            return TerrainPresets.flat(x_bounds, y_bounds, seafloor_z=-50.0)

    def _compute_bounds(self, waypoints: np.ndarray) -> BoundsConfig:
        """基于路径计算边界。"""
        bounds = BoundsConfig()
        
        # 基于航点计算边界
        x_min, x_max = waypoints[:, 0].min() - 50, waypoints[:, 0].max() + 50
        y_min, y_max = waypoints[:, 1].min() - 50, waypoints[:, 1].max() + 50
        
        bounds.x_min = x_min
        bounds.x_max = x_max
        bounds.y_min = y_min
        bounds.y_max = y_max
        bounds.z_surface = 0.0
        bounds.z_seafloor = self.terrain.min_seafloor_z if self.terrain else -50.0
        
        return bounds

    def _make_initial_state(self, waypoints: np.ndarray) -> np.ndarray:
        """根据第一个航点创建初始状态。"""
        initial_state = np.zeros(12)
        
        # 位置 = 第一个航点
        initial_state[0:3] = waypoints[0]
        
        # 计算朝向（指向第二个航点）
        if len(waypoints) > 1:
            direction = waypoints[1] - waypoints[0]
            heading = np.arctan2(direction[1], direction[0])
            pitch = -np.arctan2(direction[2], np.linalg.norm(direction[:2]))
            initial_state[4] = pitch  # pitch
            initial_state[5] = heading  # yaw
        
        # 初始前向速度
        initial_state[6] = 0.5  # u
        
        return initial_state

    def _task_reset(self) -> Dict[str, Any]:
        """重置地形跟踪任务状态。"""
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
        
        self.termination_tracker.reset()

        return {
            'task_name': self.task_name,
            'path_length': self.path.length if self.path is not None else 0.0,
            'max_cross_track_error': self._max_cross_track_error,
            'goal_threshold': self._goal_threshold,
            'target_clearance': self._target_clearance,
        }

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

    def _get_task_observation(self) -> Optional[np.ndarray]:
        """任务特定观测：高度差。"""
        clearance = self._compute_clearance()
        clearance_error = (clearance - self._target_clearance) / 10.0  # 归一化
        return np.array([np.clip(clearance_error, -1.0, 1.0)], dtype=np.float32)

    def _task_observation_space_size(self) -> int:
        """任务额外观测维度。"""
        return 1  # clearance_error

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
        
        # 2. 路径偏离过大
        if self.termination_tracker.check_path_deviation(
            state_dict, 
            max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        # 3. 步数超限
        if self.termination_tracker.check_step_limit(self._step_count, self._max_steps):
            return True
        
        # 4. 累积奖励过低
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

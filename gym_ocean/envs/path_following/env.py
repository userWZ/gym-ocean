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
from .navigation import WaypointManager


class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境。
    
    Configuration (via config dict):
        # 任务参数
        max_cross_track_error: 15.0
        goal_threshold: 5.0
        
        # 奖励权重
        reward_weights:
            progress: 1.0      # 前进奖励
            cross_track: 0.1   # 横向误差惩罚
            heading: 0.05      # 航向误差惩罚
            collision: 10.0    # 碰撞惩罚
            goal: 10.0         # 到达目标奖励
    """

    task_name = 'path_following'
    
    # 奖励组件: {名称: (默认值, 是否为惩罚)}
    REWARD_SCHEMA = {
        'progress': (1.0, False),
        'cross_track': (0.1, True),
        'heading': (0.05, True),
        'collision': (10.0, True),
        'goal': (10.0, False),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 任务参数（优先从 task_config 读取，兼容顶层覆盖）
        self._max_cross_track_error = self._get_task_param('max_cross_track_error', 15.0)
        self._goal_threshold = self._get_task_param('goal_threshold', 5.0)
        self._acceptance_radius = self.config.get('accept_rad', 5.0)
        
        # 奖励权重
        self._reward_weights = self._load_reward_weights()

        self._validate_task_config()
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0

    def _load_reward_weights(self) -> Dict[str, float]:
        """从 config.reward_weights 加载奖励权重。"""
        config_weights = self.config.get('reward_weights', {})
        
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        
        return weights

    def _validate_task_config(self) -> None:
        """校验任务基础配置与奖励权重，防止无效参数导致 NaN 或除零。"""
        if not np.isfinite(self._max_cross_track_error) or self._max_cross_track_error <= 0:
            raise ValueError(
                f"max_cross_track_error must be positive finite, got {self._max_cross_track_error}"
            )
        if not np.isfinite(self._acceptance_radius) or self._acceptance_radius <= 0:
            raise ValueError(
                f"accept_rad must be positive finite, got {self._acceptance_radius}"
            )
        if not np.isfinite(self._goal_threshold) or self._goal_threshold <= 0:
            raise ValueError(
                f"goal_threshold must be positive finite, got {self._goal_threshold}"
            )

        for name, value in self._reward_weights.items():
            if not np.isfinite(value):
                raise ValueError(f"reward_weights['{name}'] must be finite, got {value}")

    def _get_task_param(self, key: str, default: float) -> float:
        """优先从 task_config 读取任务参数，兼容旧的顶层写法。"""
        task_cfg = self.config.get('task_config', {})
        if isinstance(task_cfg, dict) and key in task_cfg:
            return task_cfg[key]
        return self.config.get(key, default)

    def _task_reset(self) -> Dict[str, Any]:
        """重置路径跟踪任务状态。"""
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

        return {
            'task_name': self.task_name,
            'path_length': self.path.length if self.path is not None else 0.0,
            'max_cross_track_error': self._max_cross_track_error,
            'goal_threshold': self._goal_threshold,
        }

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

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励。"""
        reward = 0.0
        info = {}
        w = self._reward_weights

        # 进度奖励
        progress = state_dict.get('progress', 0.0)
        path_length = state_dict.get('path_length', 1.0)
        progress_normalized = progress / max(path_length, 1.0)
        delta_progress = progress_normalized - self._last_progress
        r_progress = w['progress'] * delta_progress * 10
        self._last_progress = progress_normalized
        reward += r_progress
        info['r_progress'] = r_progress

        # 横向误差惩罚
        cte = abs(state_dict.get('cross_track_error', 0.0))
        r_cross_track = w['cross_track'] * cte / self._max_cross_track_error
        reward += r_cross_track
        info['r_cross_track'] = r_cross_track

        # 航向误差惩罚
        heading_error = abs(state_dict.get('chi_error', 0.0))
        r_heading = w['heading'] * heading_error
        reward += r_heading
        info['r_heading'] = r_heading

        # 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        # 到达目标奖励
        if state_dict.get('reached_goal', False):
            reward += w['goal']
            info['r_goal'] = w['goal']

        info['total'] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return state_dict.get('reached_goal', False)

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False):
            return True
        if state_dict.get('seafloor_collision', False):
            return True
        if abs(state_dict.get('cross_track_error', 0.0)) > self._max_cross_track_error:
            return True
        return self._check_base_truncation()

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
            raise ValueError("PathFollowingEnv requires a generated path, got None. Check world.path config.")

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

        # 禁止零长度路径段，避免后续方向角计算失败
        segment_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        if (segment_lengths <= 0).any():
            raise ValueError("Waypoints must not contain zero-length segments.")

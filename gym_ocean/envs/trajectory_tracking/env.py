"""
轨迹跟踪环境。

目标：跟踪时间参数化轨迹。
成功：在时间内完成轨迹跟踪。
失败：跟踪误差过大或碰撞。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ...utils import geomutils


class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境。

    Configuration (via config dict):
        max_position_error: 10.0
        
        reward_weights:
            position: 0.1
            velocity: 0.05
            collision: 10.0
            complete: 10.0
    """

    task_name = 'trajectory_tracking'
    
    REWARD_SCHEMA = {
        'position': (0.1, True),
        'velocity': (0.05, True),
        'collision': (10.0, True),
        'complete': (10.0, False),
    }

    def __init__(self, trajectory: Optional[Any] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)
        
        self._max_position_error = self.config.get('max_position_error', 10.0)
        self._trajectory_duration = 0.0
        self._reward_weights = self._load_reward_weights()
        self.trajectory = self._external_trajectory

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self.config.get('reward_weights', {})
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        self.trajectory_tracker.reset()
        duration = 0.0
        if self.trajectory is not None and hasattr(self.trajectory, 'duration'):
            duration = self.trajectory.duration
        elif getattr(self._world_config.path, 'trajectory_duration', None) is not None:
            duration = self._world_config.path.trajectory_duration or 0.0
        
        self._trajectory_duration = duration
        return {
            'task_name': self.task_name,
            'trajectory_duration': duration,
            'max_position_error': self._max_position_error,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        驱动轨迹跟踪器：
        - 使用世界坐标速度（将机体速度旋转到世界系）
        - 计算位置/速度误差并缓存在 tracker 中
        progress 使用当前时间，便于和轨迹时长对齐。
        """
        if self.trajectory is None:
            return self.current_time, {}

        R = geomutils.Rzyx(*self.vehicle.attitude)
        velocity_world = R @ self.vehicle.relative_velocity[:3]

        self.trajectory_tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity=velocity_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self.trajectory
        )
        return self.current_time, {}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.trajectory is None:
            return {'position_error': np.zeros(3), 'velocity_error': np.zeros(3), 'trajectory_complete': False, 'time_progress': progress}
        
        return {
            'position_error': self.trajectory_tracker.position_error,
            'velocity_error': self.trajectory_tracker.velocity_error,
            'trajectory_complete': self.trajectory.is_complete(self.current_time) if hasattr(self.trajectory, 'is_complete') else False,
            'time_progress': progress,
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """根据位置/速度误差、碰撞与完成状态累加奖励。"""
        reward = 0.0
        info = {}
        w = self._reward_weights

        position_error = state_dict.get('position_error', np.zeros(3))
        pos_norm = np.linalg.norm(position_error) if isinstance(position_error, np.ndarray) else position_error
        r_position = w['position'] * pos_norm / self._max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity_error = state_dict.get('velocity_error', np.zeros(3))
        vel_norm = np.linalg.norm(velocity_error) if isinstance(velocity_error, np.ndarray) else velocity_error
        r_velocity = w['velocity'] * vel_norm
        reward += r_velocity
        info['r_velocity'] = r_velocity

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if state_dict.get('trajectory_complete', False):
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return state_dict.get('trajectory_complete', False)

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        error = state_dict.get('position_error', 0.0)
        if isinstance(error, np.ndarray):
            error = np.linalg.norm(error)
        if error > self._max_position_error:
            return True
        return self._check_base_truncation()

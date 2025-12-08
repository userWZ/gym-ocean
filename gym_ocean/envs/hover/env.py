"""
悬停（定点保持）环境。

目标：在目标点保持位置。
成功：在容差范围内保持足够长的时间。
失败：位置误差过大或碰撞。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv


class HoverEnv(BaseAUVEnv):
    """
    悬停任务环境。

    Configuration (via config dict):
        # 任务参数
        position_tolerance: 1.0
        hold_duration: 100
        max_position_error: 20.0
        
        # 奖励权重
        reward_weights:
            position: 0.1      # 位置误差惩罚
            velocity: 0.05     # 速度惩罚
            stable: 0.1        # 稳定奖励
            collision: 10.0    # 碰撞惩罚
            success: 10.0      # 成功奖励
    """

    task_name = 'hover'
    
    REWARD_SCHEMA = {
        'position': (0.1, True),
        'velocity': (0.05, True),
        'stable': (0.1, False),
        'collision': (10.0, True),
        'success': (10.0, False),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self._position_tolerance = self.config.get('position_tolerance', 1.0)
        self._hold_duration = self.config.get('hold_duration', 100)
        self._max_position_error = self.config.get('max_position_error', 20.0)
        self._reward_weights = self._load_reward_weights()
        
        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self.config.get('reward_weights', {})
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        hover_pos = self._world_config.path.hover_position
        if hover_pos is None and self.path is not None:
            hover_pos = self.path(0.0)

        self._target_position = np.asarray(hover_pos) if hover_pos is not None else None
        self._consecutive_stable_steps = 0

        return {
            'task_name': self.task_name,
            'target_position': self._target_position.tolist() if self._target_position is not None else None,
            'position_tolerance': self._position_tolerance,
            'hold_duration': self._hold_duration,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        计算到目标点的误差并统计连续稳定步数。
        progress 使用当前时间，便于与持时长达成条件结合。
        """
        position_error = 0.0
        if self._target_position is not None:
            position_error = float(np.linalg.norm(self.vehicle.position - self._target_position))

        if self._is_stable():
            self._consecutive_stable_steps += 1
        else:
            self._consecutive_stable_steps = 0

        return self.current_time, {
            'target_position': self._target_position,
            'position_error': position_error,
            'consecutive_stable_steps': self._consecutive_stable_steps,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """聚合稳定计数与误差，用于奖励和终止判定。"""
        return {
            'target_position': task_step_info.get('target_position', self._target_position),
            'position_error': task_step_info.get('position_error', 0.0),
            'progress': progress,
            'consecutive_stable_steps': task_step_info.get('consecutive_stable_steps', 0),
            'stability_progress': min(self._consecutive_stable_steps / self._hold_duration, 1.0),
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """围绕位置/速度误差、稳定保持和安全性累加奖励。"""
        reward = 0.0
        info = {}
        w = self._reward_weights

        position_error = state_dict.get('position_error', 0.0)
        r_position = w['position'] * position_error / self._max_position_error
        reward += r_position
        info['r_position'] = r_position

        velocity = state_dict.get('velocity', np.zeros(3))
        speed = np.linalg.norm(velocity)
        r_velocity = w['velocity'] * speed
        reward += r_velocity
        info['r_velocity'] = r_velocity

        if self._is_stable():
            reward += w['stable']
            info['r_stable'] = w['stable']

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if self._consecutive_stable_steps >= self._hold_duration:
            reward += w['success']
            info['r_success'] = w['success']

        info['total'] = reward
        return reward, info

    def _is_stable(self) -> bool:
        """判断当前位置是否落在容差内，用于稳定计数。"""
        if self._target_position is None:
            return False
        return np.linalg.norm(self.vehicle.position - self._target_position) <= self._position_tolerance

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self._consecutive_stable_steps >= self._hold_duration

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if self._target_position is not None and state_dict.get('position_error', 0.0) > self._max_position_error:
            return True
        return self._check_base_truncation()

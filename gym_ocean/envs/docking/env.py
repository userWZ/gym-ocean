"""
对接任务环境。

目标：接近并与目标站对接。
成功：以正确的对准角度进入对接区域。
失败：碰撞或距离过远。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ...utils import geomutils


class DockingEnv(BaseAUVEnv):
    """
    对接任务环境。

    Configuration (via config dict):
        docking_distance: 1.0
        alignment_threshold: 10  # degrees
        max_distance: 50.0
        
        reward_weights:
            distance: 0.5
            alignment: 0.05
            collision: 10.0
            docked: 10.0
    """

    task_name = 'docking'
    
    REWARD_SCHEMA = {
        'distance': (0.5, False),      # 接近奖励
        'alignment': (0.05, True),     # 对准惩罚
        'collision': (10.0, True),
        'docked': (10.0, False),
    }

    def __init__(self, docking_position: Optional[np.ndarray] = None, *args, **kwargs):
        self._external_docking_position = docking_position
        super().__init__(*args, **kwargs)
        
        self._docking_distance_threshold = self.config.get('docking_distance', 1.0)
        self._alignment_threshold = np.deg2rad(self.config.get('alignment_threshold', 10))
        self._max_distance = self.config.get('max_distance', 50.0)
        self._reward_weights = self._load_reward_weights()
        
        self._docking_position = self._external_docking_position
        self._approach_phase = 'approach'
        self._last_distance = None

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self.config.get('reward_weights', {})
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        if self._external_docking_position is None:
            if self.path is not None and hasattr(self.path, 'waypoints'):
                self._docking_position = np.asarray(self.path.waypoints[-1])
            else:
                self._docking_position = np.zeros(3)
        else:
            self._docking_position = np.asarray(self._external_docking_position)

        self._approach_phase = 'approach'
        self._last_distance = None

        return {
            'task_name': self.task_name,
            'docking_position': self._docking_position.tolist(),
            'docking_distance_threshold': self._docking_distance_threshold,
            'alignment_threshold': np.rad2deg(self._alignment_threshold),
            'max_distance': self._max_distance,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        alignment_error = self._compute_alignment_error()

        max_dist = max(distance, self._max_distance)
        progress = max(0.0, 1 - distance / max(1.0, max_dist))

        if distance <= self._docking_distance_threshold * 3 and alignment_error <= self._alignment_threshold * 2:
            self._approach_phase = 'alignment'
        if distance <= self._docking_distance_threshold * 1.5 and alignment_error <= self._alignment_threshold * 1.5:
            self._approach_phase = 'docking'

        return progress, {
            'docking_distance': distance,
            'docking_alignment': alignment_error,
            'approach_phase': self._approach_phase,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            'docking_distance': task_step_info.get('docking_distance', 0.0),
            'docking_alignment': task_step_info.get('docking_alignment', 0.0),
            'docking_position': self._docking_position,
            'progress': progress,
            'approach_phase': task_step_info.get('approach_phase', 'approach'),
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        distance = state_dict.get('docking_distance', self._max_distance)
        alignment = state_dict.get('docking_alignment', np.pi)

        # 距离减少奖励
        if self._last_distance is not None:
            delta = self._last_distance - distance
            r_distance = w['distance'] * delta
            reward += r_distance
            info['r_distance'] = r_distance
        self._last_distance = distance

        # 对准惩罚
        r_alignment = w['alignment'] * alignment / np.pi
        reward += r_alignment
        info['r_alignment'] = r_alignment

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold:
            reward += w['docked']
            info['r_docked'] = w['docked']

        info['total'] = reward
        return reward, info

    def _compute_alignment_error(self) -> float:
        if self._docking_position is None:
            return 0.0

        direction = self._docking_position - self.vehicle.position
        horizontal = np.linalg.norm(direction[:2]) + 1e-8
        desired_heading = np.arctan2(direction[1], direction[0])
        desired_pitch = np.arctan2(-direction[2], horizontal)

        heading_error = abs(geomutils.ssa(self.vehicle.heading - desired_heading))
        pitch_error = abs(geomutils.ssa(self.vehicle.pitch - desired_pitch))
        return max(heading_error, pitch_error)

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        distance = state_dict.get('docking_distance', float('inf'))
        alignment = state_dict.get('docking_alignment', float('inf'))
        return distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if state_dict.get('docking_distance', 0.0) > self._max_distance:
            return True
        return self._check_base_truncation()

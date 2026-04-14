"""
动态目标追踪任务奖励计算。

奖励组件：
    - range_tracking:   距离带跟踪
    - bearing_alignment: 方位对齐
    - speed_matching:   相对速度匹配
    - visibility:       保持目标可观测
    - smoothness:       动作平滑度
    - energy:           能耗项（可选）
    - collision:        碰撞/贴近目标惩罚
    - success:          连续稳定追踪完成奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


class TargetTrackingReward:
    """动态目标追踪奖励计算器。"""

    def __init__(
        self,
        range_cfg: Optional[Dict[str, Any]] = None,
        bearing_cfg: Optional[Dict[str, Any]] = None,
        visibility_cfg: Optional[Dict[str, Any]] = None,
        max_distance: float = 80.0,
    ):
        range_cfg = range_cfg or {}
        bearing_cfg = bearing_cfg or {}
        visibility_cfg = visibility_cfg or {}

        self.distance_sigma = range_cfg.get('distance_sigma', 4.0)
        self.relative_speed_sigma = range_cfg.get('relative_speed_sigma', 1.0)
        self.max_distance = max_distance

        self.azimuth_sigma = bearing_cfg.get('azimuth_sigma', np.deg2rad(18.0))
        self.elevation_sigma = bearing_cfg.get('elevation_sigma', np.deg2rad(12.0))

        self.visible_bonus = visibility_cfg.get('visible_bonus', 0.5)
        self.quality_weight = visibility_cfg.get('quality_weight', 0.5)
        self.lost_penalty = visibility_cfg.get('lost_penalty', -1.0)

        self.collision_penalty = range_cfg.get('collision_penalty', -20.0)
        self.success_bonus = range_cfg.get('success_bonus', 10.0)
        self.energy_weight = range_cfg.get('energy_weight', 0.05)

        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        distance_error = float(state_dict.get('distance_error', self.max_distance))
        distance_to_target = float(state_dict.get('distance_to_target', self.max_distance))
        relative_speed = float(state_dict.get('relative_speed', self.relative_speed_sigma))
        azimuth_error = float(state_dict.get('azimuth_error', 0.0))
        elevation_error = float(state_dict.get('elevation_error', 0.0))
        target_quality = float(state_dict.get('target_quality', 0.0))
        target_detected = bool(state_dict.get('target_detected', False))

        range_score = np.exp(-(distance_error ** 2) / (2 * self.distance_sigma ** 2))
        reward_components['range_tracking'] = float(range_score - 0.5)
        info['distance_error'] = distance_error
        info['distance_to_target'] = distance_to_target

        az_score = np.exp(-(azimuth_error ** 2) / (2 * self.azimuth_sigma ** 2))
        el_score = np.exp(-(elevation_error ** 2) / (2 * self.elevation_sigma ** 2))
        reward_components['bearing_alignment'] = float(0.5 * (az_score + el_score) - 0.5)
        info['azimuth_error'] = azimuth_error
        info['elevation_error'] = elevation_error

        speed_score = np.exp(-(relative_speed ** 2) / (2 * self.relative_speed_sigma ** 2))
        reward_components['speed_matching'] = float(speed_score - 0.5)
        info['relative_speed'] = relative_speed

        if target_detected:
            reward_components['visibility'] = float(
                self.visible_bonus + self.quality_weight * target_quality
            )
        else:
            reward_components['visibility'] = float(self.lost_penalty)
        info['target_quality'] = target_quality

        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            reward_components['smoothness'] = -action_change
        else:
            action_change = 0.0
            reward_components['smoothness'] = 0.0
        info['action_change'] = action_change

        if energy_monitor is not None:
            reward_components['energy'] = -self.energy_weight * float(
                energy_monitor.get_current_power()
            )
        else:
            reward_components['energy'] = 0.0

        if (
            state_dict.get('collided', False)
            or state_dict.get('seafloor_collision', False)
            or state_dict.get('target_collision', False)
        ):
            reward_components['collision'] = self.collision_penalty
        else:
            reward_components['collision'] = 0.0

        reward_components['success'] = (
            self.success_bonus if state_dict.get('tracking_success', False) else 0.0
        )

        self._last_action = np.array(action, copy=True)
        return reward_components, info

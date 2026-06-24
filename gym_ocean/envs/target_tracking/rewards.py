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

        # 距离带追踪：distance_error 是“当前距离 - 期望跟踪距离”的误差。
        self.distance_sigma = range_cfg.get('distance_sigma', 4.0)
        self.relative_speed_sigma = range_cfg.get('relative_speed_sigma', 1.0)
        self.k_range_progress = range_cfg.get('k_range_progress', 0.0)
        self.time_penalty = range_cfg.get('time_penalty', 0.0)
        self.max_distance = max_distance

        # bearing 对齐分别约束水平/垂直测角，来自 USBL/目标状态估计。
        self.azimuth_sigma = bearing_cfg.get('azimuth_sigma', np.deg2rad(18.0))
        self.elevation_sigma = bearing_cfg.get('elevation_sigma', np.deg2rad(12.0))

        # 可见性项奖励持续探测目标；质量越高奖励越高，丢失目标直接惩罚。
        self.visible_bonus = visibility_cfg.get('visible_bonus', 0.5)
        self.quality_weight = visibility_cfg.get('quality_weight', 0.5)
        self.lost_penalty = visibility_cfg.get('lost_penalty', -1.0)

        self.collision_penalty = range_cfg.get('collision_penalty', -20.0)
        self.success_bonus = range_cfg.get('success_bonus', 10.0)
        self.energy_weight = range_cfg.get('energy_weight', 0.05)
        self.safe_clearance = range_cfg.get('safe_clearance', 8.0)
        self.clearance_penalty_scale = range_cfg.get('clearance_penalty_scale', 3.0)

        self._last_action: Optional[np.ndarray] = None
        self._last_abs_distance_error: Optional[float] = None

    def reset(self) -> None:
        """重置动作平滑度缓存。"""
        self._last_action = None
        self._last_abs_distance_error = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # state_dict 由 TargetTrackingEnv._update_task 写入，缺省值保守取大误差。
        distance_error = float(state_dict.get('distance_error', self.max_distance))
        distance_to_target = float(state_dict.get('distance_to_target', self.max_distance))
        relative_speed = float(state_dict.get('relative_speed', self.relative_speed_sigma))
        azimuth_error = float(state_dict.get('azimuth_error', 0.0))
        elevation_error = float(state_dict.get('elevation_error', 0.0))
        target_quality = float(state_dict.get('target_quality', 0.0))
        target_detected = bool(state_dict.get('target_detected', False))

        # 距离误差使用高斯核，减 0.5 后形成大致 [-0.5, 0.5] 的中心化信号。
        range_score = np.exp(-(distance_error ** 2) / (2 * self.distance_sigma ** 2))
        abs_distance_error = abs(distance_error)
        if self._last_abs_distance_error is None:
            range_progress = 0.0
        else:
            # 米制误差下降为正，远离期望距离为负；clip 避免单步异常支配奖励。
            range_progress = float(
                np.clip(self._last_abs_distance_error - abs_distance_error, -2.0, 2.0)
            )
        self._last_abs_distance_error = abs_distance_error
        reward_components['range_tracking'] = float(
            range_score - 0.5 + self.k_range_progress * range_progress + self.time_penalty
        )
        info['distance_error'] = distance_error
        info['distance_to_target'] = distance_to_target
        info['range_progress'] = range_progress

        # 方位/俯仰都对齐时 bearing_alignment 接近 +0.5。
        az_score = np.exp(-(azimuth_error ** 2) / (2 * self.azimuth_sigma ** 2))
        el_score = np.exp(-(elevation_error ** 2) / (2 * self.elevation_sigma ** 2))
        reward_components['bearing_alignment'] = float(0.5 * (az_score + el_score) - 0.5)
        info['azimuth_error'] = azimuth_error
        info['elevation_error'] = elevation_error

        # relative_speed 越接近 0，说明 AUV 与目标相对速度匹配越好。
        speed_score = np.exp(-(relative_speed ** 2) / (2 * self.relative_speed_sigma ** 2))
        reward_components['speed_matching'] = float(speed_score - 0.5)
        info['relative_speed'] = relative_speed

        # USBL/目标可见性失败时，即使距离误差暂时小，也不应继续奖励。
        if target_detected:
            reward_components['visibility'] = float(
                self.visible_bonus + self.quality_weight * target_quality
            )
        else:
            reward_components['visibility'] = float(self.lost_penalty)
        info['target_quality'] = target_quality

        # 平滑度直接使用动作差分；外层权重可调节它在总 reward 中的影响。
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            reward_components['smoothness'] = -action_change
        else:
            action_change = 0.0
            reward_components['smoothness'] = 0.0
        info['action_change'] = action_change

        if energy_monitor is not None:
            # 功率越大惩罚越大，权重较小，避免压制追踪主目标。
            reward_components['energy'] = -self.energy_weight * float(
                energy_monitor.get_current_power()
            )
        else:
            reward_components['energy'] = 0.0

        # target_collision 表示靠得过近撞到追踪目标，也按安全事件处理。
        if (
            state_dict.get('collided', False)
            or state_dict.get('seafloor_collision', False)
            or state_dict.get('target_collision', False)
        ):
            reward_components['collision'] = self.collision_penalty
        else:
            seafloor_clearance = float(state_dict.get('seafloor_clearance', np.inf))
            if np.isfinite(seafloor_clearance) and seafloor_clearance < self.safe_clearance:
                shortage = (self.safe_clearance - seafloor_clearance) / max(
                    self.safe_clearance, 1e-6
                )
                reward_components['collision'] = -self.clearance_penalty_scale * float(
                    np.clip(shortage, 0.0, 1.0)
                )
            else:
                reward_components['collision'] = 0.0

        reward_components['success'] = (
            # tracking_success 由 env 的连续稳定计数判定，而不是单步误差。
            self.success_bonus if state_dict.get('tracking_success', False) else 0.0
        )

        self._last_action = np.array(action, copy=True)
        return reward_components, info

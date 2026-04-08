"""
航点导航任务奖励计算

奖励组件：
    - progress:       每步向当前航点靠近的距离（密集信号）
    - waypoint_bonus:  到达单个航点的奖励 + 全部到达的额外奖励
    - heading_align:   航向对准（cos 航向误差）
    - speed:           朝航点方向的投影速度激励
    - stability:       姿态稳定性（roll/pitch 惩罚），防止螺旋翻滚
    - smoothness:      动作平滑度惩罚
    - collision:       碰撞惩罚
    - success:         全部航点到达的终极奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


class WaypointNavReward:
    """航点导航奖励计算器。"""

    def __init__(
        self,
        progress_cfg: Dict[str, Any] = None,
        waypoint_cfg: Dict[str, Any] = None,
        n_waypoints: int = 5,
        waypoint_threshold: float = 10.0,
        max_leg_distance: float = 150.0,
    ):
        progress_cfg = progress_cfg or {}
        waypoint_cfg = waypoint_cfg or {}

        self.time_penalty = progress_cfg.get('time_penalty', -0.01)
        self.per_waypoint_bonus = waypoint_cfg.get('per_waypoint', 50.0)
        self.all_reached_bonus = waypoint_cfg.get('all_reached', 200.0)
        self.heading_align_scale = progress_cfg.get('heading_align_scale', 1.0)
        self.speed_target = progress_cfg.get('speed_target', 1.5)
        self.speed_scale = progress_cfg.get('speed_scale', 1.0)

        self.n_waypoints = n_waypoints
        self.waypoint_threshold = waypoint_threshold
        self.max_leg_distance = max_leg_distance

        self._last_distance: Optional[float] = None
        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._last_distance = None
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        计算奖励组件。

        state_dict 需包含：
            wp_distance:      到当前航点距离
            wp_just_reached:  本步是否刚到达一个航点
            all_reached:      是否所有航点已到达
            collided / seafloor_collision
        """
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        wp_distance = float(state_dict.get('wp_distance', self.max_leg_distance))
        wp_just_reached = state_dict.get('wp_just_reached', False)
        all_reached = state_dict.get('all_reached', False)

        # 1. 进度差分 + 时间惩罚
        if self._last_distance is None:
            self._last_distance = wp_distance

        progress = self._last_distance - wp_distance
        r_progress = progress + self.time_penalty

        reward_components['progress'] = float(np.clip(r_progress, -5.0, 5.0))
        info['wp_distance'] = wp_distance
        info['step_progress'] = progress

        self._last_distance = wp_distance

        # 2. 航点到达奖励
        r_wp = 0.0
        if wp_just_reached:
            r_wp = self.per_waypoint_bonus
            self._last_distance = None
        reward_components['waypoint_bonus'] = r_wp

        # 3 & 4. 航向对准 + 投影速度（耦合计算，防止停车 reward hacking）
        attitude = state_dict.get('attitude', None)
        wp_dir = state_dict.get('wp_direction', None)
        velocity = state_dict.get('velocity', None)

        approach_speed = 0.0
        alignment = 0.0

        if (attitude is not None and wp_dir is not None and velocity is not None
                and not (wp_just_reached or all_reached)):
            wp_dir = np.asarray(wp_dir, dtype=float)
            vel = np.asarray(velocity[:3], dtype=float)
            wp_d_norm = np.linalg.norm(wp_dir)
            wp_xy_norm = np.linalg.norm(wp_dir[:2])

            if wp_d_norm > 1e-6:
                approach_speed = float(np.dot(vel, wp_dir / wp_d_norm))

            if wp_xy_norm > 1e-6:
                yaw = float(attitude[2]) if hasattr(attitude, '__len__') else 0.0
                heading = np.array([np.cos(yaw), np.sin(yaw)])
                wp_dir_xy = wp_dir[:2] / wp_xy_norm
                alignment = float(np.dot(heading, wp_dir_xy))

        # heading_align 乘以 speed gate：停车时 heading 奖励为 0
        speed_ratio = np.clip(approach_speed / max(self.speed_target, 0.1), 0.0, 1.0)
        r_heading = alignment * speed_ratio * self.heading_align_scale
        reward_components['heading_align'] = r_heading

        # 速度奖励：接近目标速度得正分，倒退得负分，停车也得负分
        r_speed = np.clip(approach_speed / max(self.speed_target, 0.1), -1.0, 1.0) * self.speed_scale
        reward_components['speed'] = r_speed

        # 5. 姿态稳定性：惩罚 roll 和过大 pitch，避免螺旋翻滚
        if attitude is not None and hasattr(attitude, '__len__') and len(attitude) >= 3:
            roll = float(attitude[0])
            pitch = float(attitude[1])
            r_stability = -(abs(roll) + 0.5 * abs(pitch))
        else:
            r_stability = 0.0
        reward_components['stability'] = r_stability

        # 6. 动作平滑度
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change
        else:
            action_change = 0.0
            r_smoothness = 0.0
        reward_components['smoothness'] = r_smoothness
        info['action_change'] = action_change

        # 7. 碰撞惩罚
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -20.0
            info['collision'] = True
        else:
            reward_components['collision'] = 0.0
            info['collision'] = False

        # 8. 全部到达
        if all_reached:
            reward_components['success'] = self.all_reached_bonus
            info['task_success'] = True
        else:
            reward_components['success'] = 0.0
            info['task_success'] = False

        self._last_action = np.array(action, copy=True)
        return reward_components, info

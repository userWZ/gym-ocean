"""
航点导航任务奖励计算

奖励组件：
    - progress:       每步向当前航点靠近的距离差分 + 时间惩罚（密集信号）
    - waypoint_bonus:  到达单个航点的奖励 + 全部到达的额外奖励
    - proximity:       连续接近奖励，距离越近值越大（exp 衰减），引导最后冲刺
    - heading_align:   航向对准 × 速度门控（停车时为 0）
    - speed:           朝航点方向的投影速度，按距离衰减（远处不奖励巡航）
    - clearance:       离底安全余量惩罚（接近海底时逐步变负）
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
        proximity_cfg: Dict[str, Any] = None,
        n_waypoints: int = 5,
        waypoint_threshold: float = 10.0,
        max_leg_distance: float = 150.0,
    ):
        progress_cfg = progress_cfg or {}
        waypoint_cfg = waypoint_cfg or {}
        proximity_cfg = proximity_cfg or {}

        # progress 相关参数：差分距离 + 时间惩罚，构成最稳定的密集信号。
        self.time_penalty = progress_cfg.get("time_penalty", -0.01)
        self.per_waypoint_bonus = waypoint_cfg.get("per_waypoint", 50.0)
        self.all_reached_bonus = waypoint_cfg.get("all_reached", 200.0)
        self.heading_align_scale = progress_cfg.get("heading_align_scale", 1.0)
        self.speed_target = progress_cfg.get("speed_target", 1.5)
        self.speed_scale = progress_cfg.get("speed_scale", 1.0)
        self.safe_clearance = progress_cfg.get("safe_clearance", 8.0)
        self.clearance_penalty_scale = progress_cfg.get("clearance_penalty_scale", 3.0)

        self.proximity_scale_dist = proximity_cfg.get("scale_dist", 30.0)

        self.n_waypoints = n_waypoints
        self.waypoint_threshold = waypoint_threshold
        self.max_leg_distance = max_leg_distance

        # _last_distance 在每个航点切换后清空，下一步重新建立差分基准。
        self._last_distance: Optional[float] = None
        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        """重置跨步缓存。"""
        self._last_distance = None
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # wp_distance 是到“当前航点”的距离，不是到最终目标的距离。
        wp_distance = float(state_dict.get("wp_distance", self.max_leg_distance))
        wp_just_reached = state_dict.get("wp_just_reached", False)
        all_reached = state_dict.get("all_reached", False)

        # 1. 进度差分 + 时间惩罚
        if self._last_distance is None:
            self._last_distance = wp_distance

        # 距离减少为正进度；clip 防止单步异常跳变主导总奖励。
        progress = self._last_distance - wp_distance
        r_progress = progress + self.time_penalty

        reward_components["progress"] = float(np.clip(r_progress, -5.0, 5.0))
        info["wp_distance"] = wp_distance
        info["step_progress"] = progress

        self._last_distance = wp_distance

        # 2. 航点到达奖励
        r_wp = 0.0
        if wp_just_reached:
            r_wp = self.per_waypoint_bonus
            # 切换到下一个航点后，下一步应以新航点距离作为差分起点。
            self._last_distance = None
        reward_components["waypoint_bonus"] = r_wp

        # 3. 接近奖励：exp 衰减，距离越近值越大，引导"最后一公里"冲刺
        if not (wp_just_reached or all_reached):
            r_proximity = float(np.exp(-wp_distance / self.proximity_scale_dist))
        else:
            r_proximity = 0.0
        reward_components["proximity"] = r_proximity

        # 4 & 5. 航向对准 + 投影速度
        attitude = state_dict.get("attitude", None)
        wp_dir = state_dict.get("wp_direction", None)
        velocity = state_dict.get("velocity", None)

        approach_speed = 0.0
        alignment = 0.0

        if (
            attitude is not None
            and wp_dir is not None
            and velocity is not None
            and not (wp_just_reached or all_reached)
        ):
            wp_dir = np.asarray(wp_dir, dtype=float)
            vel = np.asarray(velocity[:3], dtype=float)
            direction_norm = np.linalg.norm(wp_dir)
            wp_xy_distance = np.linalg.norm(wp_dir[:2])

            if direction_norm > 1e-6:
                # approach_speed 为速度在航点方向上的投影；负值表示远离航点。
                approach_speed = float(np.dot(vel, wp_dir / direction_norm))

            if wp_xy_distance > 1e-6:
                # 只用水平航向评估 yaw 对齐，深度控制交给速度/姿态项。
                yaw = float(attitude[2]) if hasattr(attitude, "__len__") else 0.0
                heading = np.array([np.cos(yaw), np.sin(yaw)])
                wp_dir_xy = wp_dir[:2] / wp_xy_distance
                alignment = float(np.dot(heading, wp_dir_xy))

        # 对齐奖励用 speed_ratio 门控，避免静止但朝向正确也拿高分。
        speed_ratio = np.clip(approach_speed / max(self.speed_target, 0.1), 0.0, 1.0)
        r_heading = alignment * speed_ratio * self.heading_align_scale
        reward_components["heading_align"] = r_heading

        # 速度奖励乘真实距离衰减因子：远处巡航几乎不得分，近处接近才值钱。
        # wp_dir 是单位方向，不能用它的范数替代 wp_distance。
        dist_gate = float(np.exp(-wp_distance / self.proximity_scale_dist))
        raw_speed = np.clip(approach_speed / max(self.speed_target, 0.1), -1.0, 1.0)
        r_speed = raw_speed * self.speed_scale * (0.2 + 0.8 * dist_gate)
        reward_components["speed"] = r_speed

        # 6. 离底安全余量。seafloor_clearance 是真实物理距离，不做归一化。
        seafloor_clearance = float(state_dict.get("seafloor_clearance", np.inf))
        if np.isfinite(seafloor_clearance) and seafloor_clearance < self.safe_clearance:
            shortage = (self.safe_clearance - seafloor_clearance) / max(self.safe_clearance, 1e-6)
            r_clearance = -self.clearance_penalty_scale * float(np.clip(shortage, 0.0, 1.0))
        else:
            r_clearance = 0.0
        reward_components["clearance"] = r_clearance
        info["seafloor_clearance"] = seafloor_clearance

        # 7. 姿态稳定性
        if attitude is not None and hasattr(attitude, "__len__") and len(attitude) >= 3:
            roll = float(attitude[0])
            pitch = float(attitude[1])
            r_stability = -(abs(roll) + 0.5 * abs(pitch))
        else:
            r_stability = 0.0
        reward_components["stability"] = r_stability

        # 8. 动作平滑度
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change
        else:
            action_change = 0.0
            r_smoothness = 0.0
        reward_components["smoothness"] = r_smoothness
        info["action_change"] = action_change

        # 9. 碰撞惩罚
        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            reward_components["collision"] = -20.0
            info["collision"] = True
        else:
            reward_components["collision"] = 0.0
            info["collision"] = False

        # 10. 全部到达
        if all_reached:
            reward_components["success"] = self.all_reached_bonus
            info["task_success"] = True
        else:
            reward_components["success"] = 0.0
            info["task_success"] = False

        self._last_action = np.array(action, copy=True)
        return reward_components, info

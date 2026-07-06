"""
航点导航任务奖励计算

奖励组件：
    - progress:       每步向当前航点靠近的距离差分（密集信号）
    - time:           每步时间惩罚，独立于 progress 权重
    - waypoint_bonus:  到达单个航点的奖励 + 全部到达的额外奖励
    - proximity:       正向推进时的接近奖励，距离越近值越大，引导最后冲刺
    - heading_align:   航向对准 × 速度门控（停车时为 0）
    - speed:           朝航点方向的投影速度，远距离保留基础推进奖励
    - clearance:       离底安全余量惩罚（接近海底时逐步变负）
    - stability:       姿态稳定性（roll/pitch 惩罚），防止螺旋翻滚
    - attitude_guard:  接近姿态截断阈值时的软惩罚
    - smoothness:      动作平滑度惩罚
    - control_effort:  控制面绝对幅值惩罚，防止长期饱和打舵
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
        time_cfg: Dict[str, Any] = None,
        waypoint_cfg: Dict[str, Any] = None,
        proximity_cfg: Dict[str, Any] = None,
        control_effort_cfg: Dict[str, Any] = None,
        attitude_guard_cfg: Dict[str, Any] = None,
        n_waypoints: int = 5,
        waypoint_threshold: float = 10.0,
        max_leg_distance: float = 150.0,
        max_roll: float = 1.05,
        max_pitch: float = 1.22,
    ):
        progress_cfg = progress_cfg or {}
        time_cfg = time_cfg or {}
        waypoint_cfg = waypoint_cfg or {}
        proximity_cfg = proximity_cfg or {}
        control_effort_cfg = control_effort_cfg or {}
        attitude_guard_cfg = attitude_guard_cfg or {}

        # progress 是纯距离差分；时间成本拆到独立组件，避免被 progress 权重放大。
        self.progress_clip = float(progress_cfg.get("clip", 5.0))
        self.time_penalty = float(time_cfg.get("step_penalty", -0.01))
        self.per_waypoint_bonus = waypoint_cfg.get("per_waypoint", 50.0)
        self.all_reached_bonus = waypoint_cfg.get("all_reached", 200.0)
        self.heading_align_scale = progress_cfg.get("heading_align_scale", 1.0)
        self.speed_target = progress_cfg.get("speed_target", 1.5)
        self.speed_scale = progress_cfg.get("speed_scale", 1.0)
        self.speed_gate_floor = progress_cfg.get("speed_gate_floor", 0.5)
        self.safe_clearance = progress_cfg.get("safe_clearance", 8.0)
        self.clearance_penalty_scale = progress_cfg.get("clearance_penalty_scale", 3.0)

        self.proximity_scale_dist = proximity_cfg.get("scale_dist", 30.0)
        self.proximity_progress_scale = proximity_cfg.get("progress_scale", 0.5)
        self.control_effort_deadband = float(control_effort_cfg.get("deadband", 0.0))
        self.control_effort_ignore_indices = {
            int(idx) for idx in control_effort_cfg.get("ignore_indices", [])
        }
        self.attitude_guard_soft_ratio = float(attitude_guard_cfg.get("soft_ratio", 0.70))
        self.attitude_guard_exponent = float(attitude_guard_cfg.get("exponent", 2.0))
        self.max_roll = float(max_roll)
        self.max_pitch = float(max_pitch)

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

        # 1. 进度差分
        if self._last_distance is None:
            self._last_distance = wp_distance

        # 距离减少为正进度；clip 防止单步异常跳变主导总奖励。
        progress = self._last_distance - wp_distance
        r_progress = progress

        reward_components["progress"] = float(
            np.clip(r_progress, -self.progress_clip, self.progress_clip)
        )
        reward_components["time"] = 0.0 if all_reached else self.time_penalty
        info["wp_distance"] = wp_distance
        info["step_progress"] = progress
        info["time_penalty"] = reward_components["time"]

        self._last_distance = wp_distance

        # 2. 航点到达奖励
        r_wp = 0.0
        if wp_just_reached:
            r_wp = self.per_waypoint_bonus
            # 切换到下一个航点后，下一步应以新航点距离作为差分起点。
            self._last_distance = None
        reward_components["waypoint_bonus"] = r_wp

        # 3. 接近奖励：只在正向推进时给，避免停在阈值外刷每步 proximity。
        if not (wp_just_reached or all_reached) and progress > 0.0:
            progress_gate = float(
                np.clip(progress / max(self.proximity_progress_scale, 1e-6), 0.0, 1.0)
            )
            r_proximity = float(np.exp(-wp_distance / self.proximity_scale_dist) * progress_gate)
        else:
            progress_gate = 0.0
            r_proximity = 0.0
        reward_components["proximity"] = r_proximity
        info["proximity_progress_gate"] = progress_gate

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

        # 速度奖励乘真实距离衰减因子，但远距离保留基础推进奖励。
        # wp_dir 是单位方向，不能用它的范数替代 wp_distance。
        dist_gate = float(np.exp(-wp_distance / self.proximity_scale_dist))
        raw_speed = np.clip(approach_speed / max(self.speed_target, 0.1), -1.0, 1.0)
        speed_gate_floor = float(np.clip(self.speed_gate_floor, 0.0, 1.0))
        speed_gate = speed_gate_floor + (1.0 - speed_gate_floor) * dist_gate
        r_speed = raw_speed * self.speed_scale * speed_gate
        reward_components["speed"] = r_speed
        info["approach_speed"] = approach_speed
        info["heading_alignment"] = alignment
        info["speed_gate"] = speed_gate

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
            roll_ratio = abs(roll) / max(self.max_roll, 1e-6)
            pitch_ratio = abs(pitch) / max(self.max_pitch, 1e-6)
            attitude_guard_ratio = max(roll_ratio, pitch_ratio)
        else:
            r_stability = 0.0
            attitude_guard_ratio = 0.0
        reward_components["stability"] = r_stability
        soft_ratio = float(np.clip(self.attitude_guard_soft_ratio, 0.0, 0.999))
        if attitude_guard_ratio > soft_ratio:
            guard_progress = (attitude_guard_ratio - soft_ratio) / max(1.0 - soft_ratio, 1e-6)
            exponent = max(self.attitude_guard_exponent, 1e-6)
            r_attitude_guard = -float(np.clip(guard_progress, 0.0, 1.0) ** exponent)
        else:
            r_attitude_guard = 0.0
        reward_components["attitude_guard"] = r_attitude_guard
        info["attitude_guard_ratio"] = attitude_guard_ratio

        # 8. 动作平滑度
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change
        else:
            action_change = 0.0
            r_smoothness = 0.0
        reward_components["smoothness"] = r_smoothness
        info["action_change"] = action_change

        # 8b. 控制面绝对幅值。smoothness 只惩罚变化量，无法约束长期饱和打舵。
        action_arr = np.asarray(action, dtype=float).ravel()
        if self.control_effort_ignore_indices:
            effort_action = np.asarray(
                [
                    value
                    for idx, value in enumerate(action_arr)
                    if idx not in self.control_effort_ignore_indices
                ],
                dtype=float,
            )
        else:
            effort_action = action_arr

        if effort_action.size:
            effort = np.maximum(np.abs(effort_action) - self.control_effort_deadband, 0.0)
            control_effort = float(np.mean(effort**2))
        else:
            control_effort = 0.0
        reward_components["control_effort"] = -control_effort
        info["control_effort"] = control_effort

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

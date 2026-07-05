"""
Docking task reward model.

奖励组成：
    distance   : 基于势函数的距离引导
    alignment  : 近距加权的对准惩罚
    speed      : 接近速度管理（近距减速至 max_contact_velocity）
    corridor   : 进近锥走廊奖励
    attitude_guard : roll/pitch 接近安全截断阈值时的负反馈
    collision  : 碰撞终止惩罚
    out_of_bounds : 越过任务距离边界的失败终端惩罚
    contact    : 漏斗几何对接质量奖励（替代旧的 docked 固定奖金）

漏斗几何模型参考：
    Palomeras & Ridao (2024). "AUV Docking Under Realistic Assumptions Using DRL"
    Esteba et al. (2021). "Docking of Non-Holonomic AUVs in Presence of Ocean Currents"
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_funnel_contact_quality(
    lateral_offset: float,
    along_distance: float,
    entry_angle: float,
    funnel_half_length: float = 2.0,
    funnel_half_width: float = 0.5,
    w1: float = 1.0,
    w2: float = 3.05,
) -> float:
    """
    计算漏斗几何对接质量 g ∈ (-∞, 1]。

    基于 Esteba et al. (2021) 提出的几何度量：
    - g = 1 表示完美对接（沿中轴线正入射）
    - 0 < g ≤ 1 表示成功但非最优入射
    - g ≤ 0 表示入射失败（角度/偏移过大，AUV 无法进入漏斗）

    坐标约定（论文 DS 坐标系）：
    - x_auv < 0 表示 AUV 在漏斗开口侧（正常接近方向）
    - y_auv 为横向偏移
    - α 为 AUV 相对 DS 中轴的航向角，0 = 正对漏斗

    参数:
        lateral_offset : AUV 相对漏斗中轴的横向偏移量 (m)
        along_distance : AUV 沿进近方向到 DS 中心的纵向距离 (m)，正值表示在开口侧
        entry_angle    : AUV 航向相对漏斗中轴的夹角 (rad)，0 = 正对漏斗
        funnel_half_length : 漏斗纵深半长 (m)
        funnel_half_width  : 漏斗入口半宽 (m)
        w1, w2 : 非对称权重因子（偏向惩罚「偏离入口」方向的角度误差）
    """
    x_auv = -max(along_distance, 0.01)
    y_auv = lateral_offset

    alpha_0 = np.arctan2(y_auv, x_auv) - np.pi
    e_alpha = entry_angle - alpha_0

    if np.sign(e_alpha) == np.sign(y_auv) and y_auv != 0:
        w = w1
    else:
        w = w2

    g = 1.0 - w * abs(e_alpha) * (1.0 + abs(alpha_0))
    return float(g)


class DockingReward:
    """Docking 任务奖励模型（含漏斗几何质量评估）。"""

    def __init__(
        self,
        weights: Dict[str, float],
        docking_distance_threshold: float,
        alignment_threshold: float,
        max_distance: float,
        cruise_speed: float = 1.5,
        max_contact_velocity: float = 0.3,
        max_roll: float = 1.05,
        max_pitch: float = 1.22,
        attitude_guard_soft_ratio: float = 0.7,
        gamma: float = 0.99,
        approach_cone_angle: float = 30.0,
        funnel_half_length: float = 2.0,
        funnel_half_width: float = 0.5,
        distance_reward_mode: str = "legacy",
    ):
        self.weights = weights
        self.docking_distance_threshold = docking_distance_threshold
        self.alignment_threshold = alignment_threshold
        self.max_distance = max_distance
        self.cruise_speed = cruise_speed
        self.max_contact_velocity = max_contact_velocity
        self.max_roll = max_roll
        self.max_pitch = max_pitch
        self.attitude_guard_soft_ratio = float(np.clip(attitude_guard_soft_ratio, 0.0, 0.99))
        self.gamma = gamma
        self.approach_cone_angle_rad = np.deg2rad(approach_cone_angle)
        self.funnel_half_length = funnel_half_length
        self.funnel_half_width = funnel_half_width
        self.distance_reward_mode = distance_reward_mode
        self._last_distance: float | None = None

    def reset(self) -> None:
        self._last_distance = None

    def compute(
        self, state_dict: Dict[str, Any], action: np.ndarray
    ) -> tuple[float, Dict[str, float]]:
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        distance = state_dict.get('docking_distance', self.max_distance)
        alignment = state_dict.get('docking_alignment', np.pi)
        approach_speed = state_dict.get('approach_speed', 0.0)
        cone_deviation = state_dict.get('cone_deviation', np.pi)
        contact_speed = state_dict.get('contact_speed', 0.0)
        lateral_offset = state_dict.get('lateral_distance', 0.0)
        along_distance = state_dict.get('along_distance', distance)
        entry_angle = state_dict.get('entry_angle', 0.0)
        attitude = state_dict.get('attitude', np.zeros(3))
        collided = (
            state_dict.get('collided', False)
            or state_dict.get('seafloor_collision', False)
        )

        # 1. Distance: potential shaping + dense proximity reward
        d_ref = max(self.max_distance * 0.1, 3.0)
        phi_now = -distance / d_ref
        if self._last_distance is not None:
            phi_last = -self._last_distance / d_ref
            r_shaping = w.get('distance', 1.0) * (self.gamma * phi_now - phi_last)
        else:
            r_shaping = 0.0
        self._last_distance = distance

        dense_gate = 1.0
        if self.distance_reward_mode == "gated":
            dense_gate = self._compute_distance_dense_gate(
                distance=distance,
                alignment=alignment,
                contact_speed=contact_speed,
                cone_deviation=cone_deviation,
                along_distance=along_distance,
            )
            info["distance_dense_gate"] = dense_gate

        r_proximity = w.get('distance', 1.0) * 0.1 * np.exp(-distance / 10.0) * dense_gate
        r_close = 0.0
        if distance < 5.0:
            r_close = w.get('distance', 1.0) * 0.5 * (1.0 - distance / 5.0) * dense_gate
        r_distance = r_shaping + r_proximity + r_close
        reward += r_distance
        info['r_distance'] = r_distance

        if distance > self.max_distance:
            overshoot_ratio = (distance - self.max_distance) / max(self.max_distance, 1e-6)
            overshoot_ratio = float(np.clip(overshoot_ratio, 0.0, 1.0))
            r_out_of_bounds = w.get('out_of_bounds', -80.0) * (1.0 + overshoot_ratio)
            reward += r_out_of_bounds
            info['r_out_of_bounds'] = r_out_of_bounds
            info['out_of_bounds_ratio'] = overshoot_ratio

        # 2. Alignment: proximity-weighted (exponential ramp, strong when close)
        proximity_weight = np.exp(-distance / 5.0)
        r_alignment = w.get('alignment', -0.3) * proximity_weight * alignment / np.pi
        reward += r_alignment
        info['r_alignment'] = r_alignment

        # 3. Approach speed management: 近距减速至 max_contact_velocity
        approach_dist = 3.0 * self.docking_distance_threshold
        if distance < approach_dist:
            desired_speed = self.max_contact_velocity
        else:
            desired_speed = np.clip(distance / 15.0, 0.1, 1.0) * self.cruise_speed
        speed_error = abs(approach_speed - desired_speed) / max(self.cruise_speed, 0.1)
        r_speed = w.get('speed', -0.1) * speed_error

        if distance < approach_dist and contact_speed > self.max_contact_velocity:
            overspeed_ratio = (contact_speed - self.max_contact_velocity) / self.max_contact_velocity
            r_speed += w.get('speed', -0.1) * overspeed_ratio * 2.0
        reward += r_speed
        info['r_speed'] = r_speed

        # 4. Approach corridor: reward for staying inside the cone
        if cone_deviation < self.approach_cone_angle_rad:
            cone_quality = 1.0 - cone_deviation / self.approach_cone_angle_rad
        else:
            cone_quality = -0.5 * min(
                (cone_deviation - self.approach_cone_angle_rad) / self.approach_cone_angle_rad,
                1.0,
            )
        r_corridor = w.get('corridor', 0.1) * cone_quality
        reward += r_corridor
        info['r_corridor'] = r_corridor

        # 5. Attitude guard: approaching the base attitude truncation limit is unsafe.
        r_attitude_guard, attitude_guard_ratio = self._compute_attitude_guard(attitude)
        if r_attitude_guard != 0.0:
            reward += r_attitude_guard
            info['r_attitude_guard'] = r_attitude_guard
            info['attitude_guard_ratio'] = attitude_guard_ratio

        # 6. Collision penalty (terminal)
        if collided:
            r_collision = w.get('collision', -20.0)
            reward += r_collision
            info['r_collision'] = r_collision

        # 7. Contact reward: 漏斗几何质量（替代旧的固定 docked 奖金）
        is_in_dock_zone = (
            distance <= self.docking_distance_threshold
            and alignment <= self.alignment_threshold
        )
        speed_ok = contact_speed <= self.max_contact_velocity

        if is_in_dock_zone:
            g = compute_funnel_contact_quality(
                lateral_offset=lateral_offset,
                along_distance=along_distance,
                entry_angle=entry_angle,
                funnel_half_length=self.funnel_half_length,
                funnel_half_width=self.funnel_half_width,
            )
            info['funnel_quality'] = g

            contact_weight = w.get('contact', 200.0)
            if speed_ok:
                r_contact = contact_weight * max(g, 0.0)
            else:
                overspeed_penalty = min(
                    (contact_speed - self.max_contact_velocity) / self.max_contact_velocity,
                    1.0,
                )
                r_contact = -abs(contact_weight) * (0.25 + overspeed_penalty)
                info['contact_overspeed_ratio'] = overspeed_penalty
            reward += r_contact
            info['r_contact'] = r_contact

        info['total'] = reward
        return reward, info

    def _compute_attitude_guard(self, attitude: Any) -> tuple[float, float]:
        weight = abs(self.weights.get('attitude_guard', 0.0))
        if weight <= 0.0 or not hasattr(attitude, "__len__") or len(attitude) < 2:
            return 0.0, 0.0

        roll = abs(float(attitude[0]))
        pitch = abs(float(attitude[1]))
        roll_ratio = roll / max(self.max_roll, 1e-6)
        pitch_ratio = pitch / max(self.max_pitch, 1e-6)
        ratio = float(max(roll_ratio, pitch_ratio))
        if ratio <= self.attitude_guard_soft_ratio:
            return 0.0, ratio

        scale = (ratio - self.attitude_guard_soft_ratio) / (
            1.0 - self.attitude_guard_soft_ratio
        )
        scale = float(np.clip(scale, 0.0, 1.0))
        return -weight * float(scale**2), ratio

    def _compute_distance_dense_gate(
        self,
        distance: float,
        alignment: float,
        contact_speed: float,
        cone_deviation: float,
        along_distance: float,
    ) -> float:
        """Gate dense proximity rewards on terminal docking readiness."""
        if along_distance <= 0.0:
            return 0.0

        dock_dist = max(self.docking_distance_threshold, 1e-6)
        near_limit = 5.0 * dock_dist
        position_score = float(np.clip(1.0 - distance / near_limit, 0.0, 1.0))
        alignment_score = float(
            np.clip(1.0 - alignment / max(2.0 * self.alignment_threshold, 1e-6), 0.0, 1.0)
        )
        cone_score = float(
            np.clip(1.0 - cone_deviation / max(self.approach_cone_angle_rad, 1e-6), 0.0, 1.0)
        )
        speed_score = float(
            np.clip(
                (1.5 * self.max_contact_velocity - contact_speed)
                / max(1.5 * self.max_contact_velocity, 1e-6),
                0.0,
                1.0,
            )
        )
        return position_score * alignment_score * cone_score * speed_score


class DockingRewardV4(DockingReward):
    """Docking reward v4。

    在基础 DockingReward 的距离/对齐/速度/走廊/接触奖励上，额外加入：
    - terminal_readiness: 进入终端区域前的综合准备度；
    - terminal_brake: 接近漏斗时提前减速；
    - terminal_attitude/lateral: 近距姿态和横向偏移约束；
    - contact_overspeed_guard: 在可对接区域内速度过快时强惩罚。
    """

    def __init__(self, *args, config: Dict[str, Any] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = config or {}
        # 这些权重只影响 v4 额外 terminal shaping，不改变父类已有 reward 分量。
        self.readiness_weight = float(cfg.get("readiness_weight", 8.0))
        self.brake_weight = float(cfg.get("brake_weight", 2.0))
        self.overspeed_guard_weight = float(cfg.get("overspeed_guard_weight", 1.2))
        self.attitude_weight = float(cfg.get("attitude_weight", 0.8))
        self.lateral_weight = float(cfg.get("lateral_weight", 0.5))

    def compute(
        self, state_dict: Dict[str, Any], action: np.ndarray
    ) -> tuple[float, Dict[str, float]]:
        # 先计算父类基础奖励，再叠加终端 shaping。
        reward, info = super().compute(state_dict, action)

        distance = state_dict.get("docking_distance", self.max_distance)
        alignment = state_dict.get("docking_alignment", np.pi)
        contact_speed = state_dict.get("contact_speed", 0.0)
        cone_deviation = state_dict.get("cone_deviation", np.pi)
        lateral_offset = state_dict.get("lateral_distance", 0.0)
        attitude = state_dict.get("attitude", np.zeros(3))

        dock_dist = max(self.docking_distance_threshold, 1e-6)
        near_limit = 3.0 * dock_dist
        # near_scale 在接近 docking zone 时趋近 1，远离时快速衰减。
        near_scale = float(np.exp(-max(distance - dock_dist, 0.0) / dock_dist))

        # readiness 是四个 [0,1] 子分数的乘积：任一关键条件不满足，总准备度就低。
        position_score = float(np.clip(1.0 - distance / near_limit, 0.0, 1.0))
        alignment_score = float(
            np.clip(1.0 - alignment / max(2.0 * self.alignment_threshold, 1e-6), 0.0, 1.0)
        )
        speed_score = float(
            np.clip(
                (1.5 * self.max_contact_velocity - contact_speed)
                / max(1.5 * self.max_contact_velocity, 1e-6),
                0.0,
                1.0,
            )
        )
        cone_score = float(
            np.clip(1.0 - cone_deviation / max(self.approach_cone_angle_rad, 1e-6), 0.0, 1.0)
        )

        readiness = (
            self.readiness_weight
            * position_score
            * alignment_score
            * speed_score
            * cone_score
        )
        reward += readiness
        info["r_terminal_readiness"] = readiness
        info["terminal_readiness"] = position_score * alignment_score * speed_score * cone_score

        if distance < near_limit:
            # 在精确接触边界之前就要求策略开始刹车，避免高速冲进成功区域。
            distance_ratio = float(np.clip(distance / near_limit, 0.0, 1.0))
            target_speed = self.max_contact_velocity * (0.75 + 0.25 * distance_ratio)
            overspeed = max(0.0, contact_speed - target_speed) / max(
                self.max_contact_velocity, 1e-6
            )
            r_brake = -self.brake_weight * near_scale * (overspeed + overspeed**2)
            reward += r_brake
            info["r_terminal_brake"] = r_brake

            roll = float(attitude[0]) if hasattr(attitude, "__len__") and len(attitude) > 0 else 0.0
            pitch = float(attitude[1]) if hasattr(attitude, "__len__") and len(attitude) > 1 else 0.0
            attitude_error = np.sqrt(roll**2 + pitch**2)
            # 近距时 roll/pitch 越大越难进入漏斗，惩罚随 near_scale 增强。
            r_attitude = -self.attitude_weight * near_scale * (attitude_error / 0.5) ** 2
            reward += r_attitude
            info["r_terminal_attitude"] = r_attitude

            lateral_ratio = min(abs(lateral_offset) / max(self.funnel_half_width, 1e-6), 2.0)
            # lateral_offset 超过入口半宽会快速变成强负反馈。
            r_lateral = -self.lateral_weight * near_scale * lateral_ratio**2
            reward += r_lateral
            info["r_terminal_lateral"] = r_lateral

        in_dock_zone = (
            distance <= self.docking_distance_threshold
            and alignment <= self.alignment_threshold
        )
        if in_dock_zone and contact_speed > self.max_contact_velocity:
            # 成功区域内速度过快不允许“带病成功”，使用 guard 覆盖潜在接触奖励。
            overspeed_ratio = (contact_speed - self.max_contact_velocity) / max(
                self.max_contact_velocity, 1e-6
            )
            contact_weight = self.weights.get("contact", 200.0)
            r_guard = -abs(contact_weight) * self.overspeed_guard_weight * (
                0.5 + overspeed_ratio
            )
            reward += r_guard
            info["r_contact_overspeed_guard"] = r_guard

        info["total"] = reward
        return reward, info

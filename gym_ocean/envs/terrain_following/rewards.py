"""地形跟踪奖励计算器。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TerrainFollowingReward:
    """
    地形跟踪奖励计算器。
    
    与 PathFollowingReward 的区别：
    - 增加 clearance（高度保持）奖励
    - 侧重于保持与海底的目标距离
    """

    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        clearance_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        target_clearance: float,
        accept_rad: float,
    ):
        """
        Args:
            tracking_cfg: 路径跟踪配置
            clearance_cfg: 高度保持配置
            obstacle_cfg: 避障配置
            target_clearance: 目标离地高度
            accept_rad: 航点接受半径
        """
        # 路径跟踪参数
        self.k_cross_track = tracking_cfg.get('k_cross_track', 0.5)
        self.k_heading = tracking_cfg.get('k_heading', 2.0)
        self.k_pitch = tracking_cfg.get('k_pitch', 2.0)
        self.k_progress = tracking_cfg.get('k_progress', 5.0)
        self.k_smoothness = tracking_cfg.get('k_smoothness', 0.1)
        self.k_control_efficiency = tracking_cfg.get('k_control_efficiency', 0.05)
        self.k_attitude = tracking_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = tracking_cfg.get('k_yaw_rate', 0.05)
        self.completion_bonus = tracking_cfg.get('completion_bonus', 100.0)
        self.accept_rad = accept_rad
        
        # 高度保持参数
        self.k_clearance = clearance_cfg.get('k_clearance', 0.1)
        self.target_clearance = target_clearance

        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])
        # 新增避障参数
        self.collision_penalty = obstacle_cfg.get('collision_penalty', -50.0)  # 碰撞大惩罚
        self.safe_distance_bonus = obstacle_cfg.get('safe_distance_bonus', 0.5)  # 安全距离正奖励
        self.danger_zone = obstacle_cfg.get('danger_zone', 0.4)  # 危险区域阈值 (归一化)

        self.reset()

    def reset(self) -> None:
        self.prev_prog = 0.0
        self._last_action: Optional[np.ndarray] = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Dict[str, float]:
        """计算一步奖励，返回标准组件命名。"""
        e = state_dict.get('cross_track_error', 0.0)
        chi_error = state_dict.get('chi_error', 0.0)
        upsilon_error = state_dict.get('upsilon_error', 0.0)
        prog = state_dict.get('progress', 0.0)
        clearance = state_dict.get('clearance', self.target_clearance)

        reward_components: Dict[str, float] = {}

        # 路径跟踪奖励
        reward_components['tracking'] = self._compute_path_tracking_reward(
            e, chi_error, upsilon_error, prog
        )
        
        # 高度保持奖励
        reward_components['clearance'] = self._compute_clearance_reward(clearance)
        
        # 完成奖励
        reward_components['completion'] = self._compute_completion_reward(state_dict)
        
        # 控制质量奖励
        smoothness_reward, energy_reward = self._compute_control_quality_reward(action, energy_monitor)
        reward_components['smoothness'] = smoothness_reward
        reward_components['energy'] = energy_reward
        
        # 姿态稳定性
        reward_components['roll_stability'] = self._compute_motion_stability_reward(state_dict)

        # 避障奖励
        if 'sensor_readings' in state_dict:
            reward_components['obstacle_avoidance'] = self._compute_obstacle_avoidance_reward(
                state_dict['sensor_readings'],
                state_dict.get('collided', False),
                self.sonar_range,
                self.sensor_span,
                self.sensor_suite
            )
        else:
            reward_components['obstacle_avoidance'] = 0.0

        # 更新状态
        self.prev_prog = prog
        self._last_action = np.array(action, copy=True)
        
        return reward_components

    def _compute_path_tracking_reward(
        self,
        e: float,
        chi_error: float,
        upsilon_error: float,
        prog: float
    ) -> float:
        """路径跟踪奖励。"""
        cross_track_reward = -(e ** 2) * self.k_cross_track
        heading_reward = -(chi_error ** 2) * self.k_heading
        pitch_reward = -(upsilon_error ** 2) * self.k_pitch

        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + pitch_reward + progress_reward

    def _compute_clearance_reward(self, clearance: float) -> float:
        """
        高度保持奖励 v2 - 增加危险区惩罚和安全距离奖励。
        
        目标：保持与海底的目标距离（target_clearance, 默认7m）。
        
        奖励逻辑：
        1. 安全区 (clearance >= target_clearance * 0.7): 给予正向奖励
        2. 警戒区 (danger_zone < clearance < safe_zone): 轻微惩罚
        3. 危险区 (clearance <= danger_zone): 强惩罚，接近海底惩罚更重
        
        Args:
            clearance: 当前离海底的距离 (米)
        
        Returns:
            奖励值 (正值表示良好，负值表示危险)
        """
        # 定义阈值
        min_safe_clearance = 3.0  # 最小安全距离 (米)
        danger_zone_clearance = 2.0  # 危险区阈值 (米)
        
        # 1. 危险区: 非常接近海底 - 强惩罚
        if clearance <= danger_zone_clearance:
            # 线性惩罚，越接近海底惩罚越重
            # clearance=2m -> penalty=-3.0, clearance=0m -> penalty=-10.0
            penalty = -3.0 - 7.0 * (1 - clearance / danger_zone_clearance)
            return penalty
        
        # 2. 警戒区: 接近最小安全距离 - 中等惩罚
        if clearance < min_safe_clearance:
            # 线性惩罚
            # clearance=3m -> penalty=-0.5, clearance=2m -> penalty=-3.0
            t = (clearance - danger_zone_clearance) / (min_safe_clearance - danger_zone_clearance)
            penalty = -3.0 + 2.5 * t
            return penalty
        
        # 3. 目标跟踪区: 保持目标高度
        clearance_error = abs(clearance - self.target_clearance)
        
        # 在安全区时给予基础正奖励
        base_reward = 0.3
        
        # 误差惩罚（平方惩罚，但幅度降低）
        error_penalty = -(clearance_error ** 2) * self.k_clearance * 0.5
        
        return base_reward + error_penalty

    def _compute_completion_reward(self, state_dict: Dict[str, Any]) -> float:
        """完成奖励。"""
        if state_dict.get('reached_goal', False):
            return self.completion_bonus
        goal_distance = state_dict.get('goal_distance')
        if goal_distance is not None and goal_distance < self.accept_rad:
            return self.completion_bonus
        return 0.0

    def _compute_control_quality_reward(
        self, action: np.ndarray, energy_monitor=None
    ) -> tuple[float, float]:
        """控制质量奖励（平滑度 + 能耗）。"""
        smoothness_reward = 0.0
        if self._last_action is not None:
            action_change = np.linalg.norm(action - self._last_action)
            smoothness_reward = -action_change * self.k_smoothness

        control_magnitude = float(np.sum(action ** 2))
        efficiency_reward = -control_magnitude * self.k_control_efficiency

        energy_reward = 0.0
        if energy_monitor is not None:
            energy_reward = energy_monitor.calculate_energy_reward()

        return smoothness_reward + efficiency_reward, energy_reward

    def _compute_motion_stability_reward(self, state_dict: Dict[str, Any]) -> float:
        """姿态稳定性奖励。"""
        roll = state_dict.get('roll', 0.0)
        pitch = state_dict.get('pitch', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 2:
            pitch = attitude[1]
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        return -(roll ** 2 + pitch ** 2) * self.k_attitude - (yaw_rate ** 2) * self.k_yaw_rate

    def _compute_obstacle_avoidance_reward(
        self,
        sensor_readings: np.ndarray,
        collided: bool,
        sonar_range: float,
        sensor_span,
        sensor_suite
    ) -> float:
        """
        改进的避障奖励函数 v3。
        
        关键修复：
        - sensor_readings 的语义是"接近度"（closeness）：0 = 远/无障碍，1 = 接触
        - 当 max(sensor_readings) ≈ 0 时，表示没有检测到障碍物，应该是安全状态
        
        特点：
        1. 碰撞时给予适度惩罚
        2. 检测到障碍物接近时给予渐进惩罚
        3. 无障碍物或远离障碍物时给予正奖励
        """
        # 碰撞惩罚
        if collided:
            return self.collision_penalty
        
        # 分析传感器读数
        # sensor_readings 是接近度 [0, 1]：0 = 最远/无障碍，1 = 接触
        max_closeness = np.max(sensor_readings)  # 最大接近度 = 最近障碍物
        
        reward = 0.0
        
        # 如果没有检测到任何障碍物（所有读数都接近0），给予正奖励
        if max_closeness < 0.01:
            # 完全安全，给予小的正奖励
            reward += self.safe_distance_bonus * 0.5
            return reward
        
        # 危险区域惩罚（当最近障碍物接近度超过阈值）
        # danger_zone 现在表示"接近度阈值"：超过此值认为危险
        closeness_threshold = 1.0 - self.danger_zone  # 0.35 -> 0.65 接近度阈值
        
        if max_closeness > closeness_threshold:
            # 接近度越高，惩罚越大
            danger_factor = (max_closeness - closeness_threshold) / (1.0 - closeness_threshold)
            penalty = -3.0 * danger_factor
            reward += penalty
        
        # 安全区域正奖励（接近度低于 0.5）
        elif max_closeness < 0.5:
            safety_factor = (0.5 - max_closeness) / 0.5
            reward += self.safe_distance_bonus * safety_factor
        
        # 正前方扇区关注
        n_horizontal = sensor_suite[0]
        center_start = max(0, n_horizontal // 2 - 2)
        center_end = min(n_horizontal, n_horizontal // 2 + 3)
        
        if sensor_readings.ndim == 2:
            front_readings = sensor_readings[:, center_start:center_end]
        else:
            front_readings = sensor_readings[center_start:center_end]
        
        front_max = np.max(front_readings)
        
        # 正前方有障碍物接近时额外惩罚
        front_threshold = 0.6  # 接近度超过 0.6 才惩罚
        if front_max > front_threshold:
            front_penalty = -2.0 * ((front_max - front_threshold) / (1.0 - front_threshold))
            reward += front_penalty
        
        return reward

    def _penalize_obstacle_closeness(
        self,
        sensor_readings: np.ndarray,
        sonar_range: float,
        sensor_span,
        sensor_suite
    ) -> float:
        """
        基于声纳读数计算避障惩罚（旧版本，保留兼容）。
        
        与 PathFollowingReward 中的实现一致。
        """
        reward_colav = 0.0
        sensor_suite_correction = 0.0
        gamma_c = sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        horizontal_angles = np.linspace(
            -sensor_span[0] / 2, sensor_span[0] / 2, sensor_suite[0]
        )
        vertical_angles = np.linspace(
            -sensor_span[1] / 2, sensor_span[1] / 2, sensor_suite[1]
        )

        for i, horizontal_angle in enumerate(horizontal_angles):
            if horizontal_angles[-1] == 0:
                horizontal_factor = 1.0
            else:
                horizontal_factor = (1 - (abs(horizontal_angle) / abs(horizontal_angles[-1])))
            for j, vertical_angle in enumerate(vertical_angles):
                if vertical_angles[-1] == 0:
                    vertical_factor = 1.0
                else:
                    vertical_factor = (1 - (abs(vertical_angle) / abs(vertical_angles[-1])))
                beta = vertical_factor * horizontal_factor + epsilon
                sensor_suite_correction += beta
                reward_colav += (
                    beta * (1 / (gamma_c * max(1 - sensor_readings[j, i], epsilon_closeness) ** 2))
                ) ** 2

        if sensor_suite_correction == 0:
            return 0.0
        return -reward_colav / sensor_suite_correction

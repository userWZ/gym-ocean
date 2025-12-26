"""
悬停任务奖励计算（重新设计版）

设计理念：
1. 正向激励为主：用"靠近目标得奖励"代替"远离目标受惩罚"
2. 条件化惩罚：速度惩罚只在目标区域内生效
3. 能量惩罚极轻：不能阻止必要的控制输出
4. 密集反馈：每步都有清晰的梯度信号

奖励组件：
    - position_tracking: 位置跟踪奖励（高斯形式，正值）
    - stability_bonus: 在目标区域内的额外奖励
    - velocity: 速度奖励（仅在目标区域内鼓励静止）
    - attitude_stability: 姿态稳定性
    - energy: 能量效率（极小权重）
    - collision: 碰撞惩罚
    - success: 任务完成奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


class HoverReward:
    """
    悬停任务奖励计算器（重新设计版）
    
    核心改进：
    1. 位置奖励使用高斯形式（正值），而非平方惩罚（负值）
    2. 速度惩罚只在目标区域内生效，不会阻止向目标移动
    3. 能量惩罚权重极小，允许必要的控制输出
    """

    def __init__(
        self,
        position_tracking_cfg: Dict[str, Any],
        attitude_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        position_tolerance: float = 1.0,
        hold_duration: int = 100,
        max_position_error: float = 20.0,
    ):
        """
        Args:
            position_tracking_cfg: 位置跟踪奖励配置
            attitude_cfg: 姿态稳定配置
            obstacle_cfg: 避障配置
            position_tolerance: 判定稳定的位置容差 (m)
            hold_duration: 成功所需持续步数
            max_position_error: 最大位置误差参考值 (m)
        """
        # 位置奖励参数
        self.sigma_position = position_tracking_cfg.get('sigma_position', 5.0)
        self.sigma_velocity = position_tracking_cfg.get('sigma_velocity', 0.2)
        self.success_bonus = position_tracking_cfg.get('success_bonus', 10.0)
        
        # 姿态参数
        self.sigma_attitude = attitude_cfg.get('sigma_attitude', 0.3)
        
        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])
        
        # 任务参数
        self.position_tolerance = position_tolerance
        self.hold_duration = hold_duration
        self.max_position_error = max_position_error
        
        # 奖励权重
        self.w_position = position_tracking_cfg.get('w_position', 1.0)
        self.w_stability = position_tracking_cfg.get('w_stability', 0.5)
        self.w_velocity = position_tracking_cfg.get('w_velocity', 0.3)
        self.w_attitude = attitude_cfg.get('w_attitude', 0.2)
        self.w_energy = position_tracking_cfg.get('w_energy', 0.01)
        
        # 内部状态
        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        """重置内部状态"""
        self._last_action = None

    def compute(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray,
        energy_monitor=None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        计算奖励组件。

        Args:
            state_dict: 状态字典
            action: 当前动作
            energy_monitor: 能量监控器（可选）

        Returns:
            reward_components: 奖励组件字典
            info: 详细信息字典
        """
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # 提取状态
        position_error = state_dict.get('position_error', 0.0)
        velocity = state_dict.get('velocity', np.zeros(3))
        attitude = state_dict.get('attitude', np.zeros(3))
        speed = float(np.linalg.norm(velocity)) if isinstance(velocity, np.ndarray) else 0.0
        consecutive_stable = state_dict.get('consecutive_stable_steps', 0)
        
        in_tolerance = position_error <= self.position_tolerance
        
        # ============================================================
        # 1. 位置奖励（高斯形式，正值！）
        # ============================================================
        # r = exp(-d²/2σ²)，范围 [0, 1]
        # 在目标点得 1，远离目标平滑衰减到 0
        r_position = float(np.exp(-0.5 * (position_error / self.sigma_position) ** 2))
        reward_components['position_tracking'] = r_position
        info['position_error'] = position_error
        info['r_position_raw'] = r_position
        
        # ============================================================
        # 2. 稳定区域奖励（在容差内额外奖励）
        # ============================================================
        if in_tolerance:
            # 离目标越近，奖励越高
            r_stability = 1.0 - (position_error / self.position_tolerance)
        else:
            r_stability = 0.0
        reward_components['stability_bonus'] = r_stability
        info['in_tolerance'] = float(in_tolerance)
        info['stability_bonus_raw'] = r_stability
        
        # ============================================================
        # 3. 速度奖励（条件化！关键改进）
        # ============================================================
        # 只有在目标区域内才惩罚速度
        # 这样不会阻止 AUV 向目标移动
        if in_tolerance:
            # 在目标区域内，鼓励保持静止
            r_velocity = float(np.exp(-0.5 * (speed / self.sigma_velocity) ** 2))
        else:
            # 不在目标区域，给予中性值（不惩罚也不奖励速度）
            r_velocity = 0.5
        reward_components['velocity'] = r_velocity
        info['speed'] = speed
        info['r_velocity_raw'] = r_velocity
        
        # ============================================================
        # 4. 姿态奖励（保持水平）
        # ============================================================
        roll = float(attitude[0]) if len(attitude) > 0 else 0.0
        pitch = float(attitude[1]) if len(attitude) > 1 else 0.0
        attitude_error = np.sqrt(roll**2 + pitch**2)
        r_attitude = float(np.exp(-0.5 * (attitude_error / self.sigma_attitude) ** 2))
        reward_components['attitude_stability'] = r_attitude
        info['attitude_error'] = attitude_error
        info['r_attitude_raw'] = r_attitude
        
        # ============================================================
        # 5. 能量惩罚（极轻！）
        # ============================================================
        # 不能让能量惩罚阻止必要的控制
        action_magnitude = float(np.sum(action ** 2))
        r_energy = -action_magnitude  # 负值，但权重很小
        reward_components['energy'] = r_energy
        info['action_magnitude'] = action_magnitude
        
        # ============================================================
        # 6. 平滑度（可选，极轻）
        # ============================================================
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change * 0.01
        else:
            r_smoothness = 0.0
        reward_components['smoothness'] = r_smoothness
        info['action_change'] = action_change if self._last_action is not None else 0.0
        
        # ============================================================
        # 7. 避障（如有传感器）
        # ============================================================
        if 'sensor_readings' in state_dict:
            r_obstacle = self._compute_obstacle_avoidance(state_dict['sensor_readings'])
        else:
            r_obstacle = 0.0
        reward_components['obstacle_avoidance'] = r_obstacle
        
        # ============================================================
        # 8. 碰撞惩罚
        # ============================================================
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -10.0
            info['collision'] = True
        else:
            reward_components['collision'] = 0.0
            info['collision'] = False
        
        # ============================================================
        # 9. 成功奖励
        # ============================================================
        if consecutive_stable >= self.hold_duration:
            reward_components['success'] = self.success_bonus
            info['task_success'] = True
        else:
            reward_components['success'] = 0.0
            info['task_success'] = False
        
        info['consecutive_stable'] = consecutive_stable
        info['stability_progress'] = min(consecutive_stable / self.hold_duration, 1.0)
        
        # 更新状态
        self._last_action = np.array(action, copy=True)
        
        return reward_components, info

    def _compute_obstacle_avoidance(self, sensor_readings: np.ndarray) -> float:
        """
        计算避障奖励（基于传感器读数）。

        Args:
            sensor_readings: 传感器读数数组

        Returns:
            float: 避障奖励（负值表示惩罚）
        """
        reward_colav = 0.0
        sensor_suite_correction = 0.0
        gamma_c = self.sonar_range / 2
        epsilon = 0.05
        epsilon_closeness = 0.05

        horizontal_angles = np.linspace(
            -self.sensor_span[0] / 2, self.sensor_span[0] / 2, self.sensor_suite[0]
        )
        vertical_angles = np.linspace(
            -self.sensor_span[1] / 2, self.sensor_span[1] / 2, self.sensor_suite[1]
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

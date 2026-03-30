"""
目标点导航任务奖励计算（潮流场环境）

设计理念：
1. 进度奖励为主（progress）：每步向目标靠近都有正向信号
2. 能量效率奖励（energy_efficiency）：鼓励借助洋流，
   当前速度在目标方向分量越大奖励越高（洋流帮忙意味着推进消耗小）
3. 动作平滑度（smoothness）：轻微惩罚突兀操控
4. 碰撞惩罚 + 到达大额奖励

奖励组件：
    - progress:          每步缩短的距离（正向密集信号）
    - energy_efficiency: 洋流在前进方向分量（借洋流得奖励）
    - smoothness:        动作平滑度
    - collision:         碰撞惩罚
    - success:           到达目标大额奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


class TidalNavReward:
    """
    目标点导航奖励计算器。

    核心设计：agent 感知洋流后主动借流导航，
    energy_efficiency 奖励项使这一行为得到正向激励。
    """

    def __init__(
        self,
        progress_cfg: Dict[str, Any] = None,
        energy_cfg: Dict[str, Any] = None,
        obstacle_cfg: Dict[str, Any] = None,
        goal_threshold: float = 5.0,
        max_distance: float = 300.0,
    ):
        """
        Args:
            progress_cfg: 进度奖励配置
            energy_cfg: 能量效率奖励配置
            obstacle_cfg: 避障配置
            goal_threshold: 到达容差 (m)
            max_distance: 最大目标距离参考值 (m)，用于归一化

        注意：每个组件的 raw 值由本类产出，外部 reward_weights 统一缩放。
        本类内部不做额外 scale 放大，避免双重缩放。
        """
        progress_cfg = progress_cfg or {}
        energy_cfg = energy_cfg or {}
        obstacle_cfg = obstacle_cfg or {}

        self.time_penalty = progress_cfg.get('time_penalty', -0.02)
        self.success_bonus = progress_cfg.get('success_bonus', 200.0)

        self.current_scale = energy_cfg.get('current_scale', 2.0)

        # 避障参数
        self.sonar_range = obstacle_cfg.get('sonar_range', 25.0)
        self.sensor_span = obstacle_cfg.get('sensor_span', [140, 140])
        self.sensor_suite = obstacle_cfg.get('sensor_suite', [15, 15])

        # 任务参数
        self.goal_threshold = goal_threshold
        self.max_distance = max_distance

        # 内部状态
        self._last_distance: Optional[float] = None
        self._last_action: Optional[np.ndarray] = None

    def reset(self) -> None:
        """episode 开始时重置内部状态。"""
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

        Args:
            state_dict: 包含 goal_distance, goal_direction, current_velocity_ned,
                        vehicle_velocity_ned 等键
            action: 当前动作向量
            energy_monitor: 能量监控器（可选，当前未使用）

        Returns:
            reward_components: 各奖励组件的值
            info: 调试信息字典
        """
        reward_components: Dict[str, float] = {}
        info: Dict[str, float] = {}

        # 提取状态
        goal_distance = float(state_dict.get('goal_distance', self.max_distance))
        goal_direction = state_dict.get('goal_direction', np.zeros(3))   
        # NED 单位向量
        current_vel = state_dict.get('current_velocity_ned', np.zeros(3))  
        # NED 洋流速度
        vehicle_vel = state_dict.get('vehicle_velocity_ned', np.zeros(3))  
        # NED 载具速度
        reached = state_dict.get('reached_goal', False)

        # ============================================================
        # 1. 进度差分奖励 + 时间惩罚
        #    raw 值由外部 reward_weights['progress'] 统一缩放
        # ============================================================
        if self._last_distance is None:
            self._last_distance = goal_distance

        progress = self._last_distance - goal_distance
        r_progress = progress + self.time_penalty

        reward_components['progress'] = float(np.clip(r_progress, -5.0, 5.0))
        info['goal_distance'] = goal_distance
        info['step_progress'] = progress
        info['time_penalty'] = self.time_penalty

        self._last_distance = goal_distance

        # ============================================================
        # 2. 方向对齐奖励（AUV 速度在目标方向的分量）
        #    正值 = 朝目标前进，负值 = 背道而驰
        # ============================================================
        if np.linalg.norm(goal_direction) > 1e-6 and np.linalg.norm(vehicle_vel) > 1e-6:
            goal_dir_unit = goal_direction / (np.linalg.norm(goal_direction) + 1e-8)
            # 载具在目标方向的速度分量
            vel_in_goal_dir = float(np.dot(vehicle_vel[:3], goal_dir_unit[:3]))
        else:
            vel_in_goal_dir = 0.0

        # 洋流在目标方向的助力分量
        if np.linalg.norm(goal_direction) > 1e-6 and np.linalg.norm(current_vel) > 1e-6:
            goal_dir_unit = goal_direction / (np.linalg.norm(goal_direction) + 1e-8)
            current_in_goal_dir = float(np.dot(current_vel[:3], goal_dir_unit[:3]))
        else:
            current_in_goal_dir = 0.0

        # 方向奖励：速度对齐 + 洋流助力
        r_energy_eff = (
            np.clip(vel_in_goal_dir, -2.0, 2.0) * 0.5    # 前进方向激励
            + np.clip(current_in_goal_dir, -1.0, 1.0) * self.current_scale  # 洋流助力
        )
        reward_components['energy_efficiency'] = float(r_energy_eff)
        info['vel_in_goal_dir'] = vel_in_goal_dir
        info['current_assist'] = current_in_goal_dir

        # ============================================================
        # 3. 动作平滑度（raw 值，外部 reward_weights['smoothness'] 缩放）
        # ============================================================
        if self._last_action is not None:
            action_change = float(np.linalg.norm(action - self._last_action))
            r_smoothness = -action_change
        else:
            action_change = 0.0
            r_smoothness = 0.0

        reward_components['smoothness'] = r_smoothness
        info['action_change'] = action_change

        # ============================================================
        # 4. 避障（如有传感器数据）
        # ============================================================
        if 'sensor_readings' in state_dict:
            r_obstacle = self._compute_obstacle_avoidance(state_dict['sensor_readings'])
        else:
            r_obstacle = 0.0
        reward_components['obstacle_avoidance'] = r_obstacle

        # ============================================================
        # 5. 碰撞惩罚
        # ============================================================
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward_components['collision'] = -20.0
            info['collision'] = True
        else:
            reward_components['collision'] = 0.0
            info['collision'] = False

        # ============================================================
        # 6. 到达目标奖励（由 self.success_bonus 配置，外部 weight 缩放）
        # ============================================================
        if reached:
            reward_components['success'] = self.success_bonus
            info['task_success'] = True
        else:
            reward_components['success'] = 0.0
            info['task_success'] = False

        self._last_action = np.array(action, copy=True)
        return reward_components, info

    def _compute_obstacle_avoidance(self, sensor_readings: np.ndarray) -> float:
        """计算避障奖励（基于声纳读数）。"""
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

        for i, ha in enumerate(horizontal_angles):
            hf = 1.0 if horizontal_angles[-1] == 0 else (1 - abs(ha) / abs(horizontal_angles[-1]))
            for j, va in enumerate(vertical_angles):
                vf = 1.0 if vertical_angles[-1] == 0 else (1 - abs(va) / abs(vertical_angles[-1]))
                beta = vf * hf + epsilon
                sensor_suite_correction += beta
                reward_colav += (
                    beta * (1 / (gamma_c * max(1 - sensor_readings[j, i], epsilon_closeness) ** 2))
                ) ** 2

        if sensor_suite_correction == 0:
            return 0.0
        return -reward_colav / sensor_suite_correction

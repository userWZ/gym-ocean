"""
地形跟踪奖励计算器 v2。

v2 改进：
- 从 7 个组件精简为 4 个核心组件
- clearance 使用连续势能场替代分段惩罚（消除梯度跳变）
- 新增航点通过即时奖励（增强正反馈）
- 移除 energy/smoothness/obstacle_avoidance 低效组件
- 提高进度奖励权重，确保前进有足够激励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class TerrainFollowingReward:
    """
    地形跟踪奖励计算器 v2。
    
    组件:
        - tracking: 路径跟踪 (cross_track + heading + progress)
        - clearance: 高度保持 (连续势能场)
        - waypoint_bonus: 航点通过即时奖励
        - attitude: 姿态稳定性
    
    已移除 (v1 → v2):
        - smoothness (贡献 ~0.01/步，增加噪声)
        - energy (贡献 ~0.01/步，不影响决策)
        - obstacle_avoidance (v2 无独立障碍物)
        - completion (被 waypoint_bonus 替代)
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
            obstacle_cfg: 避障配置 (v2 中仅用于兼容)
            target_clearance: 目标离地高度
            accept_rad: 航点接受半径
        """
        # 路径跟踪参数 (v2: 移除 pitch_error，提高 progress)
        self.k_cross_track = tracking_cfg.get('k_cross_track', 0.5)
        self.k_heading = tracking_cfg.get('k_heading', 2.0)
        self.k_progress = tracking_cfg.get('k_progress', 15.0)  # v2: 从 5.0 提高到 15.0
        self.max_cross_track = tracking_cfg.get('max_cross_track', 15.0)  # v2: 归一化用
        self.accept_rad = accept_rad

        # 高度保持参数 (v2: 连续势能场)
        self.k_clearance = clearance_cfg.get('k_clearance', 0.1)
        self.target_clearance = target_clearance
        self.k_above = clearance_cfg.get('k_above', 0.05)       # 高于目标的衰减系数
        self.k_below = clearance_cfg.get('k_below', 0.3)        # 低于目标的惩罚系数
        self.k_critical = clearance_cfg.get('k_critical', 3.0)   # 极危险区惩罚
        self.critical_threshold = clearance_cfg.get('critical_threshold', 2.0)  # 极危险阈值 (m)
        self.clearance_max_reward = clearance_cfg.get('max_reward', 1.0)

        # 航点通过奖励参数 (v2 新增)
        self.waypoint_base_bonus = tracking_cfg.get('waypoint_bonus', 15.0)
        self.completion_bonus = tracking_cfg.get('completion_bonus', 50.0)
        
        # 姿态稳定参数
        self.k_attitude = tracking_cfg.get('k_attitude', 0.1)
        self.k_yaw_rate = tracking_cfg.get('k_yaw_rate', 0.05)
        
        # 碰撞惩罚（v2 碰撞缓冲模式下的单次惩罚）
        self.collision_penalty = obstacle_cfg.get('collision_penalty', -20.0)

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
        """计算一步奖励 v2，返回标准组件命名。"""
        e = state_dict.get('cross_track_error', 0.0)
        chi_error = state_dict.get('chi_error', 0.0)
        prog = state_dict.get('progress', 0.0)
        clearance = state_dict.get('clearance', self.target_clearance)

        reward_components: Dict[str, float] = {}

        # 1. 路径跟踪奖励 (v2: 移除 pitch_error，提高 progress)
        reward_components['tracking'] = self._compute_tracking_v2(e, chi_error, prog)
        
        # 2. 高度保持奖励 (v2: 连续势能场)
        reward_components['clearance'] = self._compute_clearance_v2(clearance)
        
        # 3. 航点通过奖励 (v2 新增)
        reward_components['waypoint_bonus'] = self._compute_waypoint_bonus(state_dict)
        
        # 4. 姿态稳定性
        reward_components['roll_stability'] = self._compute_attitude(state_dict)
        
        # 5. 碰撞惩罚（v2 缓冲模式：碰撞不终止，但施加即时惩罚）
        collided = state_dict.get('collided', False) or state_dict.get('seafloor_collision', False)
        reward_components['collision'] = self.collision_penalty if collided else 0.0
        
        # 兼容性：为旧配置中可能引用的组件名提供零值
        reward_components['smoothness'] = 0.0
        reward_components['energy'] = 0.0
        reward_components['obstacle_avoidance'] = 0.0
        reward_components['completion'] = 0.0

        # 更新状态
        self.prev_prog = prog
        self._last_action = np.array(action, copy=True)
        
        return reward_components

    def _compute_tracking_v2(
        self,
        e: float,
        chi_error: float,
        prog: float
    ) -> float:
        """
        路径跟踪奖励 v2。
        
        改进:
        - 横向误差归一化到 [0,1] 后平方，避免量纲问题
        - 移除 pitch_error（俯仰由 clearance 间接控制，避免冲突）
        - k_progress 提高到 15.0，确保前进有足够正反馈
        """
        # 归一化横向偏差
        e_norm = min(abs(e) / self.max_cross_track, 1.0)
        cross_track_reward = -(e_norm ** 2) * self.k_cross_track

        heading_reward = -(chi_error ** 2) * self.k_heading

        # 仅正向进度
        progress = max(0.0, prog - self.prev_prog)
        progress_reward = progress * self.k_progress

        return cross_track_reward + heading_reward + progress_reward

    def _compute_clearance_v2(self, clearance: float) -> float:
        """
        高度保持奖励 v2 — 连续势能场。
        
        设计原则:
        - 连续可微，无分段跳变，梯度信号稳定
        - 不对称：高于目标仅奖励衰减（仍为正），低于目标才惩罚
        - 极端惩罚仅在 clearance < critical_threshold 时触发
        
        公式:
        - 安全侧 (clearance >= target): r = exp(-k_above * error²) * max_reward
        - 危险侧 (clearance < target):  r = -k_below * error² - k_critical * max(0, threshold - clearance)
        """
        error = clearance - self.target_clearance
        
        if error >= 0:
            # 高于目标高度（安全侧）—— 高斯衰减正奖励
            reward = np.exp(-self.k_above * error ** 2) * self.clearance_max_reward
        else:
            # 低于目标高度（危险侧）—— 二次惩罚
            reward = -self.k_below * error ** 2
            # 极危险区额外惩罚
            if clearance < self.critical_threshold:
                reward -= self.k_critical * (self.critical_threshold - clearance)
        
        return reward

    def _compute_waypoint_bonus(self, state_dict: Dict[str, Any]) -> float:
        """
        航点通过即时奖励 (v2 新增)。
        
        每通过一个航点给予 base_bonus 分，越靠后的航点奖励越高。
        全部通过额外给 completion_bonus。
        """
        if not state_dict.get('waypoint_just_passed', False):
            if state_dict.get('reached_goal', False):
                return self.completion_bonus
            return 0.0
        
        wp_idx = state_dict.get('waypoint_index', 0)
        total_wp = state_dict.get('total_waypoints', 1)
        
        # 递增奖励：后面的航点给更多分
        progress_factor = (wp_idx + 1) / max(total_wp, 1)
        bonus = self.waypoint_base_bonus * (0.5 + 0.5 * progress_factor)
        
        # 全部通过的额外奖励
        if state_dict.get('reached_goal', False):
            bonus += self.completion_bonus
        
        return bonus

    def _compute_attitude(self, state_dict: Dict[str, Any]) -> float:
        """姿态稳定性奖励 (简化版)。"""
        roll = state_dict.get('roll', 0.0)
        attitude = state_dict.get('attitude')
        if attitude is not None and isinstance(attitude, np.ndarray) and attitude.size >= 1:
            roll = attitude[0]
        yaw_rate = state_dict.get('yaw_rate', 0.0)
        return -(roll ** 2) * self.k_attitude - (yaw_rate ** 2) * self.k_yaw_rate

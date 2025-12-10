"""
悬停（定点保持）环境。

目标：在目标点保持位置。
成功：在容差范围内保持足够长的时间。
失败：位置误差过大或碰撞。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .rewards import HoverReward


class HoverEnv(BaseAUVEnv):
    """
    悬停任务环境。

    奖励组件（HoverReward.compute 返回）:
        - position_tracking: 位置跟踪奖励（position + velocity + stability）
        - attitude_stability: 姿态稳定性（roll + pitch + yaw_rate）
        - smoothness: 动作平滑度
        - energy: 能量效率
        - obstacle_avoidance: 避障（如有传感器）
        - collision: 碰撞惩罚
        - success: 任务完成奖励

    配置示例见 config/hover/default.yaml
    """

    task_name = 'hover'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 任务参数
        cfg = self._env_config
        task_cfg = cfg.task_config
        self._position_tolerance = task_cfg.get('position_tolerance', 1.0)
        self._hold_duration = task_cfg.get('hold_duration', 100)
        self._max_position_error = task_cfg.get('max_position_error', 20.0)

        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = HoverReward(
            position_tracking_cfg=reward_configs.get('position_tracking', {}),
            attitude_cfg=reward_configs.get('attitude_stability', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            position_tolerance=self._position_tolerance,
            hold_duration=self._hold_duration,
            max_position_error=self._max_position_error,
        )

        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0

    def _task_reset(self) -> Dict[str, Any]:
        hover_pos = self._world_config.path.hover_position
        if hover_pos is None and self.path is not None:
            hover_pos = self.path(0.0)

        self._target_position = np.asarray(hover_pos) if hover_pos is not None else None
        self._consecutive_stable_steps = 0
        self.reward_model.reset()

        return {
            'task_name': self.task_name,
            'target_position': self._target_position.tolist() if self._target_position is not None else None,
            'position_tolerance': self._position_tolerance,
            'hold_duration': self._hold_duration,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        计算到目标点的误差并统计连续稳定步数。
        progress 使用当前时间，便于与持时长达成条件结合。
        """
        position_error = 0.0
        if self._target_position is not None:
            position_error = float(np.linalg.norm(self.vehicle.position - self._target_position))

        if self._is_stable():
            self._consecutive_stable_steps += 1
        else:
            self._consecutive_stable_steps = 0

        return self.current_time, {
            'target_position': self._target_position,
            'position_error': position_error,
            'consecutive_stable_steps': self._consecutive_stable_steps,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """聚合稳定计数与误差，用于奖励和终止判定。"""
        return {
            'target_position': task_step_info.get('target_position', self._target_position),
            'position_error': task_step_info.get('position_error', 0.0),
            'progress': progress,
            'consecutive_stable_steps': task_step_info.get('consecutive_stable_steps', 0),
            'stability_progress': min(self._consecutive_stable_steps / self._hold_duration, 1.0),
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算奖励（使用二级架构）。

        Returns:
            total_reward: 加权后的总奖励
            reward_info: 包含所有组件的详细信息
        """
        # 获取奖励组件和详细信息
        reward_components, detail_info = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        # 应用权重
        reward_weights = self._env_config.reward_weights or {}
        enabled_rewards = set(self._env_config.rewards or [])

        total_reward = 0.0
        reward_info = {}

        for component_name, component_value in reward_components.items():
            # 检查是否启用该组件
            if component_name in ('collision', 'success'):
                # collision 和 success 始终计算
                weight = reward_weights.get(component_name, 1.0)
            elif component_name not in enabled_rewards:
                weight = 0.0
            else:
                weight = reward_weights.get(component_name, 1.0)

            weighted_value = component_value * weight
            total_reward += weighted_value
            reward_info[f'r_{component_name}'] = weighted_value
            reward_info[f'r_{component_name}_raw'] = component_value

        # 添加详细信息
        reward_info.update(detail_info)
        reward_info['total'] = total_reward

        return total_reward, reward_info

    def _is_stable(self) -> bool:
        """判断当前位置是否落在容差内，用于稳定计数。"""
        if self._target_position is None:
            return False
        return np.linalg.norm(self.vehicle.position - self._target_position) <= self._position_tolerance

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self._consecutive_stable_steps >= self._hold_duration

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if self._target_position is not None and state_dict.get('position_error', 0.0) > self._max_position_error:
            return True
        return self._check_base_truncation()

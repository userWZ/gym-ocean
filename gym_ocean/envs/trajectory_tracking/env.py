"""
轨迹跟踪环境。

目标：跟踪时间参数化轨迹。
成功：在时间内完成轨迹跟踪。
失败：跟踪误差过大或碰撞。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ...utils import geomutils
from .rewards import TrajectoryTrackingReward


class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境。

    奖励组件（TrajectoryTrackingReward.compute 返回）:
        - position_tracking: 位���跟踪奖励（position_error + progress）
        - velocity_tracking: 速度跟踪奖励（velocity_error）
        - attitude_tracking: 姿态跟踪奖励（pitch + yaw + stability）
        - smoothness: 动作平滑度
        - energy: 能量效率
        - obstacle_avoidance: 避障（如有传感器或距离信息）
        - collision: 碰撞惩罚
        - completion: 轨迹完成奖励

    配置示例见 config/trajectory_tracking/default.yaml
    """

    task_name = 'trajectory_tracking'

    def __init__(self, trajectory: Optional[Any] = None, *args, **kwargs):
        self._external_trajectory = trajectory
        super().__init__(*args, **kwargs)

        # 任务参数
        cfg = self._env_config
        task_cfg = cfg.task_config
        self._max_position_error = task_cfg.get('max_position_error', 10.0)
        self._trajectory_duration = 0.0
        self.trajectory = self._external_trajectory

        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = TrajectoryTrackingReward(
            position_tracking_cfg=reward_configs.get('position_tracking', {}),
            velocity_tracking_cfg=reward_configs.get('velocity_tracking', {}),
            attitude_tracking_cfg=reward_configs.get('attitude_tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            max_position_error=self._max_position_error,
        )

    def _task_reset(self) -> Dict[str, Any]:
        self.trajectory_tracker.reset()
        duration = 0.0
        if self.trajectory is not None and hasattr(self.trajectory, 'duration'):
            duration = self.trajectory.duration
        elif getattr(self._world_config.path, 'trajectory_duration', None) is not None:
            duration = self._world_config.path.trajectory_duration or 0.0
        
        self._trajectory_duration = duration
        self.reward_model.reset()
        return {
            'task_name': self.task_name,
            'trajectory_duration': duration,
            'max_position_error': self._max_position_error,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        驱动轨迹跟踪器：
        - 使用世界坐标速度（将机体速度旋转到世界系）
        - 计算位置/速度误差并缓存在 tracker 中
        progress 使用当前时间，便于和轨迹时长对齐。
        """
        if self.trajectory is None:
            return self.current_time, {}

        R = geomutils.Rzyx(*self.vehicle.attitude)
        velocity_world = R @ self.vehicle.relative_velocity[:3]

        self.trajectory_tracker.update(
            t=self.current_time,
            vehicle_position=self.vehicle.position,
            vehicle_velocity=velocity_world,
            vehicle_attitude=self.vehicle.attitude,
            trajectory=self.trajectory
        )
        return self.current_time, {}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.trajectory is None:
            return {'position_error': np.zeros(3), 'velocity_error': np.zeros(3), 'trajectory_complete': False, 'time_progress': progress}
        
        return {
            'position_error': self.trajectory_tracker.position_error,
            'velocity_error': self.trajectory_tracker.velocity_error,
            'trajectory_complete': self.trajectory.is_complete(self.current_time) if hasattr(self.trajectory, 'is_complete') else False,
            'time_progress': progress,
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
            if component_name in ('collision', 'completion'):
                # collision 和 completion 始终计算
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

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return state_dict.get('trajectory_complete', False)

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        error = state_dict.get('position_error', 0.0)
        if isinstance(error, np.ndarray):
            error = np.linalg.norm(error)
        if error > self._max_position_error:
            return True
        return self._check_base_truncation()

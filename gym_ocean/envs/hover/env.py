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
from ..components.generation import PathGenerator
from ..components.observation import ForwardLookingSonar, FLSConfig


class HoverEnv(BaseAUVEnv):
    """
    悬停任务环境。

    奖励组件（HoverReward.compute 返回）:
        - position_tracking: 位置跟踪奖励（position + velocity + stability）
        - attitude_stability: 姿态稳定性（roll + pitch + yaw_rate）
        - smoothness: 动作平滑度
        - energy: 能量效率
        - obstacle_avoidance: 避障（FLS 声纳）
        - collision: 碰撞惩罚
        - success: 任务完成奖励
    """

    task_name = 'hover'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        cfg = self._env_config
        self._position_tolerance = self._task_config.position_tolerance
        self._hold_duration = self._task_config.hold_duration
        self._max_position_error = self._task_config.max_position_error

        self.path_generator = PathGenerator()

        reward_configs = cfg.reward_configs
        self.reward_model = HoverReward(
            position_tracking_cfg=reward_configs.get('position_tracking', {}),
            attitude_cfg=reward_configs.get('attitude_stability', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            position_tolerance=self._position_tolerance,
            hold_duration=self._hold_duration,
            max_position_error=self._max_position_error,
        )

        self.fls = ForwardLookingSonar(FLSConfig.obstacle_avoidance())

        import gymnasium as gym
        base_obs = 9  # 载具状态
        base_obs += 3  # 目标相对位置
        if cfg.observe_current:
            base_obs += 3
        base_obs += self.fls.n_beams
        if cfg.energy_enabled:
            base_obs += 3

        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(base_obs,), dtype=np.float32,
        )

        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0
        self._sonar_ranges: Optional[np.ndarray] = None

    def _initialize_vehicle_state(self) -> np.ndarray:
        state = np.zeros(12)
        if self._target_position is not None:
            state[0:3] = self._target_position.copy()
        else:
            state[0:3] = np.array([0.0, 0.0, -10.0])
        return state

    def _task_reset(self) -> Dict[str, Any]:
        self.path, self.waypoints = None, None
        self._generate_obstacles()

        spawn_center = self._task_config.spawn_center
        if spawn_center is not None:
            center = np.array(spawn_center, dtype=float)
        else:
            center = np.array([0.0, 0.0, -10.0])

        spawn_radius = self._task_config.spawn_radius
        if spawn_radius is not None and spawn_radius > 0:
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            radius = np.random.uniform(0, spawn_radius)
            target_pos = center + direction * radius
        else:
            target_pos = center.copy()

        min_clearance = 3.0
        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(target_pos[0], target_pos[1])
            if target_pos[2] < seafloor_z + min_clearance:
                target_pos[2] = seafloor_z + min_clearance

        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            target_pos[2] = np.clip(target_pos[2], z_min, z_max)

        self._target_position = target_pos
        self._consecutive_stable_steps = 0
        self.reward_model.reset()
        self.fls.reset()
        self._sonar_ranges = None

        return {
            'task_name': self.task_name,
            'target_position': self._target_position.tolist(),
            'position_tolerance': self._position_tolerance,
            'hold_duration': self._hold_duration,
        }

    def _on_reset_complete(self) -> None:
        self._sonar_ranges = self.fls.scan(
            self.vehicle.position, self.vehicle.attitude,
            self.terrain, self.obstacles, self.np_random,
        )

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        position_error = 0.0
        if self._target_position is not None:
            position_error = float(np.linalg.norm(self.vehicle.position - self._target_position))

        if self._is_stable():
            self._consecutive_stable_steps += 1
        else:
            self._consecutive_stable_steps = 0

        self._sonar_ranges = self.fls.scan(
            self.vehicle.position, self.vehicle.attitude,
            self.terrain, self.obstacles, self.np_random,
        )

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
        return {
            'target_position': task_step_info.get('target_position', self._target_position),
            'position_error': task_step_info.get('position_error', 0.0),
            'progress': progress,
            'consecutive_stable_steps': task_step_info.get('consecutive_stable_steps', 0),
            'stability_progress': min(self._consecutive_stable_steps / self._hold_duration, 1.0),
        }

    def _get_observation(self) -> np.ndarray:
        from ..components.observation import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_energy_state,
        )

        obs_parts = []

        obs_parts.append(normalize_vehicle_state(self.vehicle))

        if self._target_position is not None:
            relative_pos = self._target_position - self.vehicle.position
            obs_parts.append(np.clip(relative_pos / 50.0, -1, 1))
        else:
            obs_parts.append(np.zeros(3))

        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))

        if self._sonar_ranges is not None:
            obs_parts.append(self.fls.ranges_to_distances_normalized(self._sonar_ranges))
        else:
            obs_parts.append(np.ones(self.fls.n_beams, dtype=np.float32))

        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))

        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict, action, energy_monitor=self.energy_monitor,
        )

        reward_weights = self._env_config.reward_weights or {}
        enabled_rewards = set(self._env_config.rewards or [])

        total_reward = 0.0
        reward_info = {}

        for component_name, component_value in reward_components.items():
            if component_name in ('collision', 'success'):
                weight = reward_weights.get(component_name, 1.0)
            elif component_name not in enabled_rewards:
                weight = 0.0
            else:
                weight = reward_weights.get(component_name, 1.0)

            weighted_value = component_value * weight
            total_reward += weighted_value
            reward_info[f'r_{component_name}'] = weighted_value
            reward_info[f'r_{component_name}_raw'] = component_value

        reward_info.update(detail_info)
        reward_info['total'] = total_reward

        return total_reward, reward_info

    def _is_stable(self) -> bool:
        if self._target_position is None:
            return False
        return np.linalg.norm(self.vehicle.position - self._target_position) <= self._position_tolerance

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self._consecutive_stable_steps >= self._hold_duration

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if self._target_position is not None and state_dict.get('position_error', 0.0) > self._max_position_error:
            return True
        return self._check_base_truncation(state_dict)

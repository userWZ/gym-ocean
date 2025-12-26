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
from ..components.path_generator import PathGenerator
from ...environment.obstacles.generator import ObstacleGenerator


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

        # 任务参数 (从 TaskConfig 获取)
        cfg = self._env_config
        self._position_tolerance = self._task_config.position_tolerance
        self._hold_duration = self._task_config.extra.get('hold_duration', 100)
        self._max_position_error = self._task_config.extra.get('max_position_error', 20.0)

        self.path_generator = PathGenerator()
        self.obstacle_generator = ObstacleGenerator()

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
        
        # 观测空间：由当前任务自行管理观测维度
        import gymnasium as gym
        sonar_cfg = cfg.sonar
        if getattr(sonar_cfg, "downsample", False):
            sonar_size = sonar_cfg.downsampled_size[0] * sonar_cfg.downsampled_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        base_obs = 9  # 载具状态
        base_obs += 3  # 目标相对位置 (Hover 任务关键信息)
        if cfg.observe_current:
            base_obs += 3  # 海流
        base_obs += sonar_size  # 声纳
        if cfg.energy_enabled:
            base_obs += 3  # 能量

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs,),
            dtype=np.float32,
        )

        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0

    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 AUV 位置。
        
        支持三种模式：
        1. 默认：初始化到目标位置（hover_position）
        2. 固定偏移：通过 initial_offset 指定相对于目标的偏移
        3. 随机偏移：通过 random_init_radius 指定随机偏移半径
        """
        state = np.zeros(12)
        
        # 获取悬停目标位置
        path_cfg = self._task_config.path
        hover_pos = path_cfg.hover_position
        if hover_pos is not None:
            target_pos = np.array(hover_pos, dtype=float)
        elif self.waypoints is not None and len(self.waypoints) > 0:
            target_pos = self.waypoints[0].copy()
        else:
            target_pos = np.array([0.0, 0.0, -10.0])
        
        # 计算初始位置
        pos = target_pos.copy()
        
        # 检查是否有固定偏移
        initial_offset = getattr(path_cfg, 'initial_offset', None)
        if initial_offset is not None:
            pos = pos + np.array(initial_offset, dtype=float)
        
        # 检查是否有随机偏移
        random_init_radius = getattr(path_cfg, 'random_init_radius', None)
        if random_init_radius is not None and random_init_radius > 0:
            # 在球体内随机采样
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            radius = np.random.uniform(0, random_init_radius)
            pos = pos + direction * radius
        
        # 如果有地形，确保不与海底碰撞
        min_clearance = 3.0
        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(pos[0], pos[1])
            if pos[2] < seafloor_z + min_clearance:
                pos[2] = seafloor_z + min_clearance
        
        # 约束在边界内
        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            pos[2] = np.clip(pos[2], z_min, z_max)
        
        state[0:3] = pos
        
        # 悬停任务：初始速度为 0
        # state[6:9] 已经是 0
        
        return state

    def _task_reset(self) -> Dict[str, Any]:
        path_cfg = self._task_config.path
        
        # 如果需要，生成路径信息（主要用于获取 hover_pos 或 waypoints）
        if path_cfg.type != 'none':
             self.path, self.waypoints = self.path_generator.generate(
                path_cfg,
                self.terrain,
                self.bounds
             )
        else:
             self.path, self.waypoints = None, None

        # 生成障碍物
        obs_cfg = self._task_config.obstacles
        if obs_cfg.count is not None and obs_cfg.count > 0 or obs_cfg.preset != 'none':
             self.obstacles = self.obstacle_generator.generate(
                obs_cfg,
                path=self.path,
                waypoints=self.waypoints,
                bounds=self.bounds,
                terrain=self.terrain
             )

        hover_pos = path_cfg.hover_position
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

    def _get_observation(self) -> np.ndarray:
        """构建观测向量（悬停任务包含目标相对位置）。"""
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_energy_state,
            process_sonar,
        )
        
        obs_parts = []
        
        # 1. 载具状态 (9维)
        obs_parts.append(normalize_vehicle_state(self.vehicle))
        
        # 2. 目标相对位置 (3维) - Hover 任务关键信息
        if self._target_position is not None:
            relative_pos = self._target_position - self.vehicle.position
            # 归一化：假设最大距离 50m
            normalized_rel_pos = relative_pos / 50.0
            obs_parts.append(np.clip(normalized_rel_pos, -1, 1))
        else:
            obs_parts.append(np.zeros(3))
        
        # 3. 海流速度 (3维，如果启用)
        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))
        
        # 4. 声纳观测
        sensor_readings = self.sensor_system.get_sensor_readings()
        sonar_cfg = self._env_config.sonar
        obs_parts.append(process_sonar(
            sensor_readings,
            downsample=sonar_cfg.downsample,
            target_size=tuple(sonar_cfg.downsampled_size)
        ))
        
        # 5. 能量状态 (3维，如果启用)
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))
        
        return np.concatenate(obs_parts).astype(np.float32)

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

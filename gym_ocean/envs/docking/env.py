"""
对接任务环境。

目标：接近并与目标站对接。
成功：以正确的对准角度进入对接区域。
失败：碰撞或距离过远。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ...utils import geomutils
from .rewards import DockingReward


class DockingEnv(BaseAUVEnv):
    """
    对接任务环境。

    Configuration (via config dict):
        docking_distance: 1.0
        alignment_threshold: 10  # degrees
        max_distance: 50.0
        
        reward_weights:
            distance: 0.5
            alignment: 0.05
            collision: 10.0
            docked: 10.0
    """

    task_name = 'docking'
    
    REWARD_SCHEMA = {
        'distance': (0.5, False),      # 接近奖励
        'alignment': (0.05, True),     # 对准惩罚
        'collision': (10.0, True),
        'docked': (10.0, False),
    }

    def __init__(self, docking_position: Optional[np.ndarray] = None, *args, **kwargs):
        self._external_docking_position = docking_position
        super().__init__(*args, **kwargs)
        
        # 任务参数 (从 TaskConfig 获取)
        self._docking_distance_threshold = self._task_config.extra.get('docking_distance', 1.0)
        self._alignment_threshold = np.deg2rad(self._task_config.extra.get('alignment_threshold', 10))
        self._max_distance = self._task_config.extra.get('max_distance', 50.0)
        self._reward_weights = self._load_reward_weights()
        self.reward_model = DockingReward(
            weights=self._reward_weights,
            docking_distance_threshold=self._docking_distance_threshold,
            alignment_threshold=self._alignment_threshold,
            max_distance=self._max_distance,
        )
        
        self._docking_position = self._external_docking_position
        self._approach_phase = 'approach'
        self._last_distance = None
        
        # 观测空间：对接任务使用统一的基础观测
        import gymnasium as gym
        sonar_cfg = self._env_config.sonar
        if sonar_cfg.downsample:
            ds_size = sonar_cfg.downsampled_size
            sonar_size = ds_size[0] * ds_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        base_obs = 9  # 载具状态
        base_obs += 3  # 对接站相对位置（RL必需）
        base_obs += 3  # 接近方向（RL必需）
        if self._env_config.observe_current:
            base_obs += 3  # 海流
        base_obs += sonar_size  # 声纳
        if self._env_config.energy_enabled:
            base_obs += 3  # 能量

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(base_obs,),
            dtype=np.float32,
        )
        
        # 加载对接站配置
        self._load_docking_station_config()

    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 AUV 到对接站前方一定距离处，朝向随机。
        
        Note: _task_reset() 已在此之前调用，_docking_position 已设置。
        """
        state = np.zeros(12)
        
        if self._docking_position is not None:
            # 在对接站前方随机距离 (20-40m)
            distance = self.np_random.uniform(20, 40)
            approach_dir = self.docking_station['approach_direction']
            
            # 计算初始位置
            base_pos = self._docking_position - approach_dir * distance
            
            # 添加横向偏移 (±10m)
            lateral_offset = self.np_random.uniform(-10, 10)
            # 计算一个与 approach_dir 垂直的向量，用于横向偏移
            if np.isclose(approach_dir[0], 0) and np.isclose(approach_dir[1], 0):
                perpendicular = np.array([1, 0, 0])
            else:
                perpendicular = np.array([-approach_dir[1], approach_dir[0], 0])
            perpendicular = perpendicular / (np.linalg.norm(perpendicular) + 1e-8)
            base_pos += perpendicular * lateral_offset
            
            state[0:3] = base_pos
            
            # 随机朝向
            state[5] = self.np_random.uniform(-np.pi, np.pi)  # yaw
            
            # 初始前向速度
            state[6] = 0.5
        else:
            state[0:3] = [0, 0, -10]
            state[6] = 0.5
        
        return state

    def _load_docking_station_config(self) -> None:
        """加载对接站可视化配置。"""
        station_config = self._task_config.docking_station or {}
        extra = self._task_config.extra or {}
        
        self.docking_station = {
            'type': station_config.get('type', 'cylinder'),
            'radius': station_config.get('radius', 3.0),
            'height': station_config.get('height', 2.0),
            'dock_opening': station_config.get('dock_opening', {
                'radius': 1.5,
                'depth': 2.0,
            }),
            'approach_cone': extra.get('approach_cone', station_config.get('approach_cone', {
                'length': 15.0,
                'angle': 30,
                'visible': True,
            })),
            'beacons': extra.get('beacons', station_config.get('beacons', {
                'count': 4,
                'radius': 0.4,
                'color': 'yellow',
            })),
            'approach_direction': np.array([1, 0, 0]),
            'randomization': extra.get('randomization', station_config.get('randomization', {
                'enabled': False,
                'position': {'x_range': [30, 100], 'y_range': [-50, 50], 'z_range': [-40, -15]},
                'direction': {'mode': 'fixed', 'fixed_direction': [1, 0, 0]},
            })),
        }

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self._env_config.reward_weights or {}
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        # 随机化对接站位置和方向
        self._randomize_docking_station()
        
        self._approach_phase = 'approach'
        self._last_distance = None
        self.reward_model.reset()

        return {
            'task_name': self.task_name,
            'docking_position': self._docking_position.tolist(),
            'docking_distance_threshold': self._docking_distance_threshold,
            'alignment_threshold': np.rad2deg(self._alignment_threshold),
            'max_distance': self._max_distance,
            'approach_direction': self.docking_station['approach_direction'].tolist(),
        }
    
    def _randomize_docking_station(self) -> None:
        """随机初始化对接站位置和方向。"""
        rand_config = self.docking_station.get('randomization', {})
        
        if self._external_docking_position is not None:
            # 使用外部指定的位置
            self._docking_position = np.asarray(self._external_docking_position)
        elif rand_config.get('enabled', False):
            # 随机生成位置
            pos_config = rand_config.get('position', {})
            x_range = pos_config.get('x_range', [30, 100])
            y_range = pos_config.get('y_range', [-50, 50])
            z_range = pos_config.get('z_range', [-40, -15])
            
            x = self.np_random.uniform(x_range[0], x_range[1])
            y = self.np_random.uniform(y_range[0], y_range[1])
            z = self.np_random.uniform(z_range[0], z_range[1])
            self._docking_position = np.array([x, y, z])
        elif self.path is not None and hasattr(self.path, 'waypoints'):
            self._docking_position = np.asarray(self.path.waypoints[-1])
        else:
            self._docking_position = np.zeros(3)
        
        # 随机化方向
        if rand_config.get('enabled', False):
            dir_config = rand_config.get('direction', {})
            mode = dir_config.get('mode', 'fixed')
            
            if mode == 'random_horizontal':
                # 水平面内随机方向
                angle = self.np_random.uniform(0, 2 * np.pi)
                self.docking_station['approach_direction'] = np.array([np.cos(angle), np.sin(angle), 0])
            elif mode == 'random_3d':
                # 3D 随机方向
                yaw = self.np_random.uniform(0, 2 * np.pi)
                pitch_range = dir_config.get('pitch_range', [-15, 15])
                pitch = np.deg2rad(self.np_random.uniform(pitch_range[0], pitch_range[1]))
                self.docking_station['approach_direction'] = np.array([
                    np.cos(yaw) * np.cos(pitch),
                    np.sin(yaw) * np.cos(pitch),
                    np.sin(pitch)
                ])
            else:
                # 固定方向
                fixed_dir = dir_config.get('fixed_direction', [1, 0, 0])
                self.docking_station['approach_direction'] = np.array(fixed_dir)
        else:
            self.docking_station['approach_direction'] = np.array([1, 0, 0])

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        计算与对接点的距离/姿态误差并推进阶段：
        - approach: 远距离接近
        - alignment: 距离/姿态均进入粗对准区
        - docking: 近距离精对准，可触发完成判定
        """
        distance = float(np.linalg.norm(self.vehicle.position - self._docking_position))
        alignment_error = self._compute_alignment_error()

        max_dist = max(distance, self._max_distance)
        progress = max(0.0, 1 - distance / max(1.0, max_dist))

        if distance <= self._docking_distance_threshold * 3 and alignment_error <= self._alignment_threshold * 2:
            self._approach_phase = 'alignment'
        if distance <= self._docking_distance_threshold * 1.5 and alignment_error <= self._alignment_threshold * 1.5:
            self._approach_phase = 'docking'

        return progress, {
            'docking_distance': distance,
            'docking_alignment': alignment_error,
            'approach_phase': self._approach_phase,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """汇总距离、对准误差和阶段信息供奖励/终止使用。"""
        return {
            'docking_distance': task_step_info.get('docking_distance', 0.0),
            'docking_alignment': task_step_info.get('docking_alignment', 0.0),
            'docking_position': self._docking_position,
            'progress': progress,
            'approach_phase': task_step_info.get('approach_phase', 'approach'),
        }

    def _get_observation(self) -> np.ndarray:
        """构建观测向量（包含对接站相对位置和接近方向）。"""
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_energy_state,
            process_sonar,
        )
        
        obs_parts = []
        
        # 1. 载具状态 (9维)
        obs_parts.append(normalize_vehicle_state(self.vehicle))
        
        # 2. 对接站相对位置 (3维) - 归一化到 max_distance
        if self._docking_position is not None:
            relative_pos = self._docking_position - self.vehicle.position
            normalized_rel = relative_pos / max(self._max_distance, 1.0)
            obs_parts.append(np.clip(normalized_rel, -1, 1).astype(np.float32))
        else:
            obs_parts.append(np.zeros(3, dtype=np.float32))
        
        # 3. 接近方向 (3维) - 单位向量，范围已在 [-1, 1]
        approach_dir = self.docking_station.get('approach_direction', np.array([1, 0, 0]))
        obs_parts.append(np.asarray(approach_dir, dtype=np.float32))
        
        # 4. 海流速度 (3维，如果启用)
        if self._env_config.observe_current:
            current_velocity = np.zeros(3)
            if self.current is not None:
                current_velocity = self.current(self.vehicle.state)
            obs_parts.append(normalize_current_velocity(current_velocity))
        
        # 5. 声纳观测
        sensor_readings = self.sensor_system.get_sensor_readings()
        sonar_cfg = self._env_config.sonar
        obs_parts.append(process_sonar(
            sensor_readings,
            downsample=sonar_cfg.downsample,
            target_size=tuple(sonar_cfg.downsampled_size)
        ))
        
        # 6. 能量状态 (3维，如果启用)
        if self._env_config.energy_enabled:
            obs_parts.append(normalize_energy_state(self.energy_monitor))
        
        return np.concatenate(obs_parts).astype(np.float32)

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """基于距离缩减、姿态对准与安全事件累加奖励。"""
        return self.reward_model.compute(state_dict, action)

    def _compute_alignment_error(self) -> float:
        """使用期望航向/俯仰与当前姿态的最坏差值作为对准误差。"""
        if self._docking_position is None:
            return 0.0

        direction = self._docking_position - self.vehicle.position
        horizontal = np.linalg.norm(direction[:2]) + 1e-8
        desired_heading = np.arctan2(direction[1], direction[0])
        desired_pitch = np.arctan2(-direction[2], horizontal)

        heading_error = abs(geomutils.ssa(self.vehicle.heading - desired_heading))
        pitch_error = abs(geomutils.ssa(self.vehicle.pitch - desired_pitch))
        return max(heading_error, pitch_error)

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        distance = state_dict.get('docking_distance', float('inf'))
        alignment = state_dict.get('docking_alignment', float('inf'))
        return distance <= self._docking_distance_threshold and alignment <= self._alignment_threshold

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        # 距离过远
        if state_dict.get('docking_distance', 0.0) > self._max_distance:
            return True
        # 基础截断（碰撞、步数、奖励、姿态）
        return self._check_base_truncation(state_dict)

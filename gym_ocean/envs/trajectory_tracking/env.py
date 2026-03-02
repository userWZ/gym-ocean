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
from ..components.navigation import TrajectoryTracker
from ..components.path_generator import PathGenerator
from ...environment.obstacles.generator import ObstacleGenerator
import gymnasium as gym

class TrajectoryTrackingEnv(BaseAUVEnv):
    """
    时间参数化轨迹跟踪环境。

    奖励组件（TrajectoryTrackingReward.compute 返回）:
        - position_tracking: 位置跟踪奖励（position_error + progress）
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

        # 任务参数 (从 TaskConfig 获取)
        cfg = self._env_config
        self._max_position_error = self._task_config.extra.get('max_position_error', 10.0)
        self._trajectory_duration = self._task_config.trajectory_duration
        self.trajectory = self._external_trajectory

        # 导航组件
        self.trajectory_tracker = TrajectoryTracker(
            K_p=self._task_config.extra.get('trajectory_K_p', 1.0),
            K_d=self._task_config.extra.get('trajectory_K_d', 2.0),
        )

        self.path_generator = PathGenerator()
        self.obstacle_generator = ObstacleGenerator()

        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = TrajectoryTrackingReward(
            position_tracking_cfg=reward_configs.get('position_tracking', {}),
            velocity_tracking_cfg=reward_configs.get('velocity_tracking', {}),
            attitude_tracking_cfg=reward_configs.get('attitude_tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            max_position_error=self._max_position_error,
        )
        
        # 观测空间：轨迹跟踪任务不包含航向误差观测
        sonar_cfg = cfg.sonar
        if getattr(sonar_cfg, "downsample", False):
            sonar_size = sonar_cfg.downsampled_size[0] * sonar_cfg.downsampled_size[1]
        else:
            sonar_size = sonar_cfg.horizontal_beams * sonar_cfg.vertical_beams

        base_obs = 9  # 载具状态
        base_obs += 3  # 轨迹参考点相对位置（RL必需）
        base_obs += 1  # 时间进度 t/T（RL必需）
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

    def _initialize_vehicle_state(self) -> np.ndarray:
        """
        初始化 AUV 到轨迹起点（或航点起点），朝向随机。
        确保位置不与地形碰撞。
        """
        state = np.zeros(12)
        
        if self.trajectory is not None and hasattr(self.trajectory, '__call__'):
            # 轨迹起点
            pos = np.array(self.trajectory(0.0), dtype=float)
        elif self.waypoints is not None and len(self.waypoints) > 0:
            pos = self.waypoints[0].copy()
        else:
            pos = np.array([0.0, 0.0, -10.0])
        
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
        
        # Align initial heading with trajectory direction when available
        if self.trajectory is not None and hasattr(self.trajectory, 'velocity'):
            v0 = self.trajectory.velocity(0.0)
            if np.linalg.norm(v0[:2]) > 1e-6:
                desired_yaw = np.arctan2(v0[1], v0[0])
                state[5] = desired_yaw + np.random.uniform(-0.3, 0.3)
            else:
                state[5] = np.random.uniform(-np.pi, np.pi)
        elif self.waypoints is not None and len(self.waypoints) >= 2:
            delta = self.waypoints[1] - self.waypoints[0]
            if np.linalg.norm(delta[:2]) > 1e-6:
                desired_yaw = np.arctan2(delta[1], delta[0])
                state[5] = desired_yaw + np.random.uniform(-0.3, 0.3)
            else:
                state[5] = np.random.uniform(-np.pi, np.pi)
        else:
            state[5] = np.random.uniform(-np.pi, np.pi)
        
        # Initial forward velocity
        state[6] = 0.5
        
        return state

    def _task_reset(self) -> Dict[str, Any]:
        path_cfg = self._task_config.path
        
        # 如果需要，生成路径信息（主要用于获取初始位置 waypoints）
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

        # If no external trajectory but we have waypoints, create one
        # using constant-velocity timing so trajectory_complete can trigger
        if self._external_trajectory is not None:
            self.trajectory = self._external_trajectory
        elif self.waypoints is not None and len(self.waypoints) >= 2:
            from ..components.navigation import create_constant_velocity_trajectory
            cruise_speed = self._task_config.extra.get('cruise_speed', 1.5)
            self.trajectory = create_constant_velocity_trajectory(
                np.array(self.waypoints), velocity=cruise_speed,
            )

        self.trajectory_tracker.reset()
        duration = 0.0
        if self.trajectory is not None and hasattr(self.trajectory, 'duration'):
            duration = self.trajectory.duration
        elif getattr(path_cfg, 'trajectory_duration', None) is not None:
            duration = path_cfg.trajectory_duration or 0.0
        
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

    def _get_observation(self) -> np.ndarray:
        """构建观测向量（包含轨迹参考点相对位置和时间进度）。"""
        from ..components.observation_utils import (
            normalize_vehicle_state,
            normalize_current_velocity,
            normalize_energy_state,
            process_sonar,
        )
        
        obs_parts = []
        
        # 1. 载具状态 (9维)
        obs_parts.append(normalize_vehicle_state(self.vehicle))
        
        # 2. 轨迹参考点相对位置 (3维) - 归一化到 max_position_error
        ref_relative = np.zeros(3, dtype=np.float32)
        if self.trajectory is not None and callable(self.trajectory):
            duration = getattr(self.trajectory, 'duration', self._trajectory_duration)
            if duration > 0:
                t_norm = min(self.current_time / duration, 1.0)
                ref_pos = np.asarray(self.trajectory(t_norm), dtype=np.float64)
            else:
                ref_pos = np.asarray(self.trajectory(0.0), dtype=np.float64)
            ref_relative = (ref_pos - self.vehicle.position) / max(self._max_position_error, 1.0)
            ref_relative = np.clip(ref_relative, -1, 1).astype(np.float32)
        elif self.waypoints is not None and len(self.waypoints) > 0:
            wp_idx = min(
                getattr(self, '_current_waypoint_idx', 0),
                len(self.waypoints) - 1,
            )
            ref_pos = np.asarray(self.waypoints[wp_idx], dtype=np.float64)
            ref_relative = (ref_pos - self.vehicle.position) / max(self._max_position_error, 1.0)
            ref_relative = np.clip(ref_relative, -1, 1).astype(np.float32)
        obs_parts.append(ref_relative)
        
        # 3. 归一化进度 (1维): t/T if trajectory mode, else step/max_steps
        duration = self._trajectory_duration
        if duration > 0:
            progress = min(self.current_time / duration, 1.0)
        else:
            progress = min(self._step_count / max(self._max_steps, 1), 1.0)
        obs_parts.append(np.array([progress], dtype=np.float32))
        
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
        # 位置误差过大
        error = state_dict.get('position_error', 0.0)
        if isinstance(error, np.ndarray):
            error = np.linalg.norm(error)
        if error > self._max_position_error:
            return True
        # 基础截断（碰撞、步数、奖励、姿态）
        return self._check_base_truncation(state_dict)

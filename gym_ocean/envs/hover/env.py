"""
悬停（定点保持）环境。

目标：在目标点保持位置。
成功：在容差范围内保持足够长的时间。
失败：位置误差过大或碰撞。

实现要点：
- 目标点在 reset 时采样，车辆默认从目标点出生；训练重点是抵抗扰动、海流和
  动作噪声，而不是先解决长距离导航。
- _consecutive_stable_steps 是成功条件的核心锁存计数；只有连续保持在容差内
  才会成功。
- position_error 同时进入 reward、termination 和 info，观测则提供 signed
  relative position，便于策略判断修正方向。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from ..components import TerminationReason
from ..components.generation import PathGenerator
from ..components.observation import ObsBounds
from .rewards import HoverReward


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

    task_name = "hover"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # position_tolerance 控制成功半径；max_position_error 控制失败半径。
        self._position_tolerance = self.task_config.position_tolerance
        self._hold_duration = self.task_config.hold_duration
        self._max_position_error = self.task_config.max_position_error

        self.path_generator = PathGenerator()

        reward_configs = self.env_config.reward_configs
        # HoverReward 把位置、姿态、动作平滑、能耗拆开，便于判断是位置保持
        # 失败还是姿态/控制抖动导致失败。
        self.reward_model = HoverReward(
            position_tracking_cfg=reward_configs.get("position_tracking", {}),
            attitude_cfg=reward_configs.get("attitude_stability", {}),
            obstacle_cfg=reward_configs.get("obstacle_avoidance", {}),
            position_tolerance=self._position_tolerance,
            hold_duration=self._hold_duration,
            max_position_error=self._max_position_error,
        )

        self._init_fls()
        self._init_dvl()

        _mpe = self._max_position_error
        # 任务观测只有目标相对位置，bounds 使用最大允许位置误差。
        task_bounds = ObsBounds(
            low=np.array([-_mpe, -_mpe, -_mpe], dtype=np.float32),
            high=np.array([_mpe, _mpe, _mpe], dtype=np.float32),
        )
        self.observation_space = self._build_obs_space(task_bounds)

        self._target_position: Optional[np.ndarray] = None
        self._consecutive_stable_steps = 0

    def _initialize_vehicle_state(self) -> np.ndarray:
        """在目标点初始化车辆，隔离定点保持能力。"""
        state = np.zeros(12)
        if self._target_position is not None:
            state[0:3] = self._target_position.copy()
        else:
            state[0:3] = np.array([0.0, 0.0, -10.0])
        return state

    def _task_reset(self) -> Dict[str, Any]:
        """采样目标悬停点，并确保该点在地形和边界约束内。"""
        spawn_center = self.task_config.spawn_center
        if spawn_center is not None:
            center = np.array(spawn_center, dtype=float)
        else:
            center = np.array([0.0, 0.0, -10.0])

        spawn_radius = self.task_config.spawn_radius
        if spawn_radius is not None and spawn_radius > 0:
            # 在球形邻域里随机目标点，形成轻量 domain randomization。
            direction = self.np_random.standard_normal(3)
            direction = direction / np.linalg.norm(direction)
            radius = self.np_random.uniform(0, spawn_radius)
            target_pos = center + direction * radius
        else:
            target_pos = center.copy()

        min_clearance = 3.0
        if self.terrain is not None:
            seafloor_z = self.terrain.get_seafloor_z(target_pos[0], target_pos[1])
            if target_pos[2] < seafloor_z + min_clearance:
                # 确保目标点不在海底以下；否则“成功悬停”物理上不可达。
                target_pos[2] = seafloor_z + min_clearance

        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            target_pos[2] = np.clip(target_pos[2], z_min, z_max)

        self._target_position = target_pos
        self._consecutive_stable_steps = 0
        self.reward_model.reset()
        if self.fls is not None:
            self.fls.reset()
        if self.dvl is not None:
            self.dvl.reset()
        self._sonar_ranges = None

        return {
            "task_name": self.task_name,
            "target_position": self._target_position.tolist(),
            "position_tolerance": self._position_tolerance,
            "hold_duration": self._hold_duration,
        }

    def _get_obstacle_generation_context(self) -> Dict[str, Any]:
        if self._target_position is None:
            return {}
        # 障碍物生成器可用目标点避免把悬停目标直接堵住。
        return {
            "reference_points": np.asarray([self._target_position]),
        }

    def _on_reset_complete(self) -> None:
        # 首帧观测需要 FLS 已经扫描过目标附近障碍。
        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

    def _update_task(self, base_state: Dict[str, Any]) -> Dict[str, Any]:
        """更新位置误差、稳定计数和传感器状态。"""
        position_error = 0.0
        if self._target_position is not None:
            position_error = float(np.linalg.norm(self.vehicle.position - self._target_position))

        if self._is_stable():
            # 连续稳定才计数，中途离开容差会清零。
            self._consecutive_stable_steps += 1
        else:
            self._consecutive_stable_steps = 0

        if self.fls is not None:
            self._sonar_ranges = self.fls.scan(
                self.vehicle.position,
                self.vehicle.attitude,
                self.terrain,
                self.obstacles,
                self.np_random,
            )

        return {
            # 本任务以仿真时间作为 progress 标量
            "progress": self.current_time,
            "target_position": self._target_position,
            "position_error": position_error,
            "consecutive_stable_steps": self._consecutive_stable_steps,
            # stability_progress 是 [0,1] 的成功进度，给 reward/info 使用。
            "stability_progress": min(self._consecutive_stable_steps / self._hold_duration, 1.0),
        }

    def _build_task_observation(self) -> list:
        """返回目标相对位置向量 target - position。"""
        if self._target_position is not None:
            relative_pos = self._target_position - self.vehicle.position
            return [relative_pos.astype(np.float32)]
        return [np.zeros(3, dtype=np.float32)]

    def _compute_reward(
        self, state_dict: Dict[str, Any], action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward_components, detail_info = self.reward_model.compute(
            state_dict,
            action,
            energy_monitor=self.energy_monitor,
        )

        reward_weights = self.env_config.reward_weights or {}

        total_reward = 0.0
        reward_info = {}

        for component_name, component_value in reward_components.items():
            # 悬停 reward 默认所有组件都启用；具体权重由配置决定。
            weight = reward_weights.get(component_name, 1.0)
            weighted_value = component_value * weight
            total_reward += weighted_value
            reward_info[f"r_{component_name}"] = weighted_value
            reward_info[f"r_{component_name}_raw"] = component_value

        reward_info.update(detail_info)
        reward_info["total"] = total_reward

        return total_reward, reward_info

    def _is_stable(self) -> bool:
        """当前位置是否落在悬停成功容差内。"""
        if self._target_position is None:
            return False
        return (
            np.linalg.norm(self.vehicle.position - self._target_position)
            <= self._position_tolerance
        )

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """连续稳定达到 hold_duration 后成功终止。"""
        if self._consecutive_stable_steps >= self._hold_duration:
            self.termination_tracker.set_success(
                stable_steps=self._consecutive_stable_steps,
                position_error=state_dict.get("position_error", 0.0),
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """离目标太远或通用安全条件触发时截断。"""
        if (
            self._target_position is not None
            and state_dict.get("position_error", 0.0) > self._max_position_error
        ):
            self.termination_tracker.set_truncated(
                TerminationReason.OUT_OF_BOUNDS,
                position_error=state_dict.get("position_error", 0.0),
                max_position_error=self._max_position_error,
            )
            return True
        return self._check_base_truncation(state_dict)

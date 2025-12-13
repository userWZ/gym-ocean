"""
路径跟踪环境。

目标：跟踪预定义路径并到达目标点。
成功：到达最后一个航路点。
失败：碰撞或路径偏离过大。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .navigation import WaypointManager
from .rewards import PathFollowingReward
from ..components import TerminationTracker, TerminationReason


class PathFollowingEnv(BaseAUVEnv):
    """
    路径跟踪环境。
    
    奖励组件（PathFollowingReward.compute 返回）:
        - tracking: 路径跟踪奖励（cross_track + heading + pitch + progress）
        - obstacle_avoidance: 基于声纳的避障惩罚
        - roll_stability: 姿态稳定性惩罚
        - smoothness: 动作平滑度惩罚
        - energy: 能耗惩罚/效率奖励
        - completion: 到达终点奖励（默认不启用）
    
    终止原因追踪:
        通过 termination_tracker 追踪任务终止的具体原因，
        可在 info['termination'] 中获取详细信息。
    
    配置示例见 config/path_following/default.yaml
    """

    task_name = 'path_following'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 任务参数
        cfg = self._env_config
        task_cfg = cfg.task_config
        self._max_cross_track_error = task_cfg.get('max_cross_track_error', 15.0)
        self._goal_threshold = task_cfg.get('goal_threshold', 5.0)
        self._acceptance_radius = cfg.navigation.waypoint_acceptance
        
        # 终止原因追踪器
        self.termination_tracker = TerminationTracker(verbose=False)
        
        # 奖励模型
        reward_configs = cfg.reward_configs
        self.reward_model = PathFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            accept_rad=self._acceptance_radius,
        )
        
        self._last_waypoint_info: Dict[str, Any] = self._empty_waypoint_info()
        self._last_progress = 0.0

    def _task_reset(self) -> Dict[str, Any]:
        """重置路径跟踪任务状态。"""
        self._validate_task_setup()
        self.path_follower.reset()
        if self.path is not None and hasattr(self.path, 'waypoints'):
            self.waypoint_manager = WaypointManager(
                self.path.waypoints,
                acceptance_radius=self._acceptance_radius
            )
        else:
            self.waypoint_manager = None
        self._last_waypoint_info = self._empty_waypoint_info()
        self._last_progress = 0.0
        if hasattr(self, 'reward_model'):
            self.reward_model.reset()
        
        # 重置终止追踪器
        self.termination_tracker.reset()

        return {
            'task_name': self.task_name,
            'path_length': self.path.length if self.path is not None else 0.0,
            'max_cross_track_error': self._max_cross_track_error,
            'goal_threshold': self._goal_threshold,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        执行路径跟踪任务步骤：
        - 计算沿路径的进度参数 u（0~path_length）
        - 更新纯跟踪控制器获取偏航/俯仰误差
        - 更新航路点状态（已达/剩余距离）
        """
        if self.path is None:
            self._last_waypoint_info = self._empty_waypoint_info()
            return 0.0, {'waypoints': self._last_waypoint_info}

        current_waypoint = (
            self.waypoint_manager.current_waypoint_index
            if self.waypoint_manager is not None else 0
        )
        progress = self.path.get_closest_u(self.vehicle.position, current_waypoint)

        self.path_follower.update(
            self.vehicle.position,
            self.vehicle.relative_velocity,
            self.vehicle.attitude,
            self.path,
            progress
        )

        self._last_waypoint_info = self._update_waypoints(progress)
        return progress, {'waypoints': self._last_waypoint_info}

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """构建任务状态字典。"""
        tracking = self.path_follower.get_normalized_errors()
        waypoint_info = task_step_info.get('waypoints', self._empty_waypoint_info())

        return {
            'progress': progress,
            'path_length': self.path.length if self.path is not None else 1.0,
            'cross_track_error': self.path_follower.cross_track_error,
            'heading_error': tracking['heading_error_norm'] * np.pi,
            'pitch_error': tracking['pitch_error_norm'] * np.pi,
            'chi_error': tracking['heading_error_norm'],
            'upsilon_error': tracking['pitch_error_norm'],
            'reached_goal': waypoint_info.get('all_reached', False),
            'goal_distance': waypoint_info.get('goal_distance', 0.0),
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        return None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """计算路径跟踪奖励（委托 PathFollowingReward）。"""
        components = self.reward_model.compute(state_dict, action, energy_monitor=self.energy_monitor)

        # 从配置读取启用的组件和权重
        cfg = self._env_config
        enabled = cfg.rewards or list(components.keys())
        weights = cfg.reward_weights or {}

        reward = 0.0
        info: Dict[str, float] = {}

        for name, raw_val in components.items():
            info[f'raw_{name}'] = raw_val
            if name in enabled:
                w = weights.get(name, 1.0)
                weighted = w * raw_val
                reward += weighted
                info[f'weighted_{name}'] = weighted

        info['total'] = reward
        return reward, info

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        """检查是否成功完成任务"""
        self.termination_tracker.set_step_count(self._step_count)
        
        if state_dict.get('reached_goal', False):
            self.termination_tracker.set_success(
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0),
                goal_distance=state_dict.get('goal_distance', 0)
            )
            return True
        return False

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        """
        检查是否失败截断，并记录详细失败原因。
        
        失败原因可通过 self.termination_tracker.get_termination_info() 获取。
        """
        self.termination_tracker.set_step_count(self._step_count)
        
        # 1. 障碍物碰撞
        if self.termination_tracker.check_collision(state_dict):
            return True
        
        # 2. 路径偏离过大
        if self.termination_tracker.check_path_deviation(
            state_dict, 
            max_cross_track_error=self._max_cross_track_error
        ):
            return True
        
        # 3. 涡流危险区域检查
        if self.current is not None:
            # 从配置中获取涡流安全距离比例，默认 0.3（不能进入 30% 半径内）
            vortex_min_ratio = self._env_config.task_config.get('vortex_min_distance_ratio', 0.3)
            if self.termination_tracker.check_vortex_proximity(
                self.vehicle.position,
                self.current,
                min_distance_ratio=vortex_min_ratio
            ):
                return True
        
        # 4. 步数超限
        if self.termination_tracker.check_step_limit(self._step_count, self._max_steps):
            return True
        
        # 5. 累积奖励过低
        if self.termination_tracker.check_reward_threshold(
            self._cumulative_reward, 
            self._min_reward
        ):
            return True
        
        return False
    
    def get_termination_reason(self) -> 'TerminationReason':
        """获取当前终止原因"""
        return self.termination_tracker.reason
    
    def get_termination_info(self) -> Dict[str, Any]:
        """
        获取详细的终止信息
        
        Returns:
            包含以下字段的字典:
            - reason: 终止原因 (str)
            - reason_category: 原因类别 (success/collision/deviation/resource/other)
            - terminated: 是否成功终止
            - truncated: 是否失败截断
            - success: 是否成功
            - step_count: 终止时的步数
            - details: 详细信息字典
        """
        return self.termination_tracker.get_termination_info().to_dict()

    def _update_waypoints(self, progress: float) -> Dict[str, Any]:
        """推进航路点管理器并返回当前航路点信息。"""
        if self.waypoint_manager is not None:
            info = self.waypoint_manager.update(self.vehicle.position, progress)
            info['goal_distance'] = self.waypoint_manager.get_distance_to_goal(self.vehicle.position)
            return info
        return self._empty_waypoint_info()

    def _empty_waypoint_info(self) -> Dict[str, Any]:
        """空航路点信息占位，避免 None 判定分支。"""
        return {'current_waypoint': 0, 'total_waypoints': 0, 'all_reached': False, 'goal_distance': 0.0}

    def _validate_task_setup(self) -> None:
        """在 reset 时校验路径与航点约束，确保任务可运行。"""
        if self.path is None:
            raise ValueError("PathFollowingEnv requires a generated path, got None. Check world.path config.")

        waypoints = getattr(self.path, 'waypoints', None)
        if waypoints is None:
            raise ValueError("PathFollowingEnv requires path.waypoints to be available.")

        if len(waypoints) < 2:
            raise ValueError(f"At least 2 waypoints are required, got {len(waypoints)}")

        if not np.isfinite(waypoints).all():
            raise ValueError("Waypoints contain non-finite values.")

        # 确保航点在安全水柱范围内，避免出水或撞底
        if self.bounds is not None:
            z_min, z_max = self.bounds.operational_z_range
            z_vals = waypoints[:, 2]
            if (z_vals < z_min).any() or (z_vals > z_max).any():
                raise ValueError(
                    f"Waypoints z out of operational range [{z_min}, {z_max}]. "
                    f"Observed range [{z_vals.min()}, {z_vals.max()}]."
                )

        # 禁止零长度路径段，避免后续方向角计算失败
        segment_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        if (segment_lengths <= 0).any():
            raise ValueError("Waypoints must not contain zero-length segments.")

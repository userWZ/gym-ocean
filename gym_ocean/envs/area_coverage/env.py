"""
区域覆盖任务环境。

目标：使用 AUV 传感器完成指定区域的覆盖。
成功：达到目标覆盖率（如 95%）。
失败：碰撞、能量耗尽或离开任务边界。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..base_env import BaseAUVEnv
from .coverage_map import CoverageMap, CoverageMapConfig


class AreaCoverageEnv(BaseAUVEnv):
    """
    区域覆盖环境。

    Configuration (via config dict):
        bounds: [0, 100, 0, 100]  # [x_min, x_max, y_min, y_max]
        resolution: 5.0
        sensor_radius: 10.0
        target_coverage: 0.95
        max_bounds_violation: 20.0
        coverage_milestones: [0.25, 0.5, 0.75, 0.9, 0.95]
        
        reward_weights:
            coverage: 1.0
            new_cell: 0.1
            revisit: 0.01
            milestone: 2.0
            collision: 10.0
            complete: 10.0
    """

    task_name = 'area_coverage'
    
    REWARD_SCHEMA = {
        'coverage': (1.0, False),
        'new_cell': (0.1, False),
        'revisit': (0.01, True),
        'milestone': (2.0, False),
        'collision': (10.0, True),
        'complete': (10.0, False),
    }

    def __init__(self, coverage_local_size: int = 11, *args, **kwargs):
        self.coverage_local_size = coverage_local_size
        super().__init__(*args, **kwargs)
        
        # 从配置中提取边界，支持两种格式：
        # 1. 嵌套格式: bounds.area = [x_min, x_max, y_min, y_max]
        # 2. 列表格式: bounds = [x_min, x_max, y_min, y_max]
        bounds_cfg = self.config.get('bounds', {})
        if isinstance(bounds_cfg, dict):
            bounds = bounds_cfg.get('area', [0.0, 100.0, 0.0, 100.0])
        else:
            bounds = bounds_cfg
        self._bounds: Tuple[float, float, float, float] = tuple(bounds)
        self._resolution = self.config.get('resolution', 5.0)
        self._sensor_radius = self.config.get('sensor_radius', 10.0)
        self._target_coverage = self.config.get('target_coverage', 0.95)
        self._max_bounds_violation = self.config.get('max_bounds_violation', 20.0)
        self._coverage_milestones: List[float] = self.config.get('coverage_milestones', [0.25, 0.5, 0.75, 0.9, 0.95])
        
        self._reward_weights = self._load_reward_weights()
        
        map_config = CoverageMapConfig(
            bounds=self._bounds,
            resolution=self._resolution,
            sensor_radius=self._sensor_radius,
        )
        self.coverage_map = CoverageMap(map_config)
        
        self._achieved_milestones: set = set()
        self._total_distance = 0.0
        self._last_position: Optional[np.ndarray] = None
        self._last_coverage = 0.0

    def _load_reward_weights(self) -> Dict[str, float]:
        config_weights = self.config.get('reward_weights', {})
        weights = {}
        for name, (default, is_penalty) in self.REWARD_SCHEMA.items():
            value = config_weights.get(name, default)
            weights[name] = -abs(value) if is_penalty else abs(value)
        return weights

    def _task_reset(self) -> Dict[str, Any]:
        obstacles = self._format_obstacles_for_task()
        self.coverage_map.reset(obstacles=obstacles)
        
        self._achieved_milestones.clear()
        self._total_distance = 0.0
        self._last_position = None
        self._last_coverage = 0.0
        
        return {
            'task_name': self.task_name,
            'bounds': self._bounds,
            'resolution': self._resolution,
            'sensor_radius': self._sensor_radius,
            'target_coverage': self._target_coverage,
            'grid_shape': (self.coverage_map.nx, self.coverage_map.ny),
            'total_free_cells': self.coverage_map.total_free_cells,
        }

    def _task_step(self, state_dict: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """
        驱动覆盖地图更新：
        - 记录航迹距离与当前覆盖率
        - 检查新的覆盖里程碑（如 25%、50% 等）
        """
        position = self.vehicle.position
        self.coverage_map.update(position)
        
        if self._last_position is not None:
            self._total_distance += np.linalg.norm(position[:2] - self._last_position[:2])
        self._last_position = position.copy()
        
        current_coverage = self.coverage_map.get_coverage_rate()
        new_milestones = []
        for milestone in self._coverage_milestones:
            if milestone not in self._achieved_milestones and current_coverage >= milestone:
                self._achieved_milestones.add(milestone)
                new_milestones.append(milestone)
        
        return current_coverage, {
            'coverage_rate': current_coverage,
            'new_milestones': new_milestones,
            'total_distance': self._total_distance,
        }

    def _build_task_state(
        self,
        base_state: Dict[str, Any],
        progress: float,
        task_step_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """封装当前覆盖率、里程碑与累计里程。"""
        return {
            'progress': progress,
            'current_coverage': task_step_info.get('coverage_rate', progress),
            'new_milestones': task_step_info.get('new_milestones', []),
            'total_distance': task_step_info.get('total_distance', 0.0),
        }

    def _get_task_observation(self) -> Optional[np.ndarray]:
        """
        任务观测由三部分拼接：
        - local_coverage: 以 AUV 为中心的局部覆盖网格
        - uncovered_direction: 未覆盖区域的指向向量（单位平面）
        - coverage_rate: 全局覆盖率
        """
        coverage_obs = self._get_coverage_observation(self.vehicle.position, local_size=self.coverage_local_size)
        local_map = coverage_obs['local_coverage'].flatten()
        uncovered_dir = coverage_obs['uncovered_direction']
        coverage_rate = coverage_obs['coverage_rate']
        return np.concatenate([local_map, uncovered_dir, coverage_rate])

    def _task_observation_space_size(self) -> int:
        return self.coverage_local_size ** 2 + 2 + 1

    def _get_coverage_observation(self, position: np.ndarray, local_size: int = 11) -> Dict[str, np.ndarray]:
        return {
            'local_coverage': self.coverage_map.get_local_coverage_map(position, local_size).astype(np.float32),
            'uncovered_direction': self.coverage_map.get_uncovered_direction(position).astype(np.float32),
            'coverage_rate': np.array([self.coverage_map.get_coverage_rate()], dtype=np.float32),
        }

    def _format_obstacles_for_task(self) -> Optional[List[Tuple[float, float, float]]]:
        """提取圆形障碍物参数，供覆盖地图屏蔽网格使用。"""
        formatted = []
        for obs in self.obstacles:
            if hasattr(obs, 'position') and hasattr(obs, 'radius'):
                formatted.append((float(obs.position[0]), float(obs.position[1]), float(getattr(obs, 'radius', 0.0))))
        return formatted or None

    def _compute_reward(
        self,
        state_dict: Dict[str, Any],
        action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        reward = 0.0
        info = {}
        w = self._reward_weights

        current_coverage = state_dict.get('current_coverage', 0.0)
        
        delta_coverage = current_coverage - self._last_coverage
        r_coverage = w['coverage'] * delta_coverage * 10
        self._last_coverage = current_coverage
        reward += r_coverage
        info['r_coverage'] = r_coverage

        new_milestones = state_dict.get('new_milestones', [])
        if new_milestones:
            r_milestone = w['milestone'] * len(new_milestones)
            reward += r_milestone
            info['r_milestone'] = r_milestone

        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            reward += w['collision']
            info['r_collision'] = w['collision']

        if current_coverage >= self._target_coverage:
            reward += w['complete']
            info['r_complete'] = w['complete']

        info['total'] = reward
        return reward, info

    def _check_bounds_violation(self, position: np.ndarray) -> bool:
        """计算到边界的最近距离，超出容忍距离则视为越界。"""
        x, y = position[0], position[1]
        x_min, x_max, y_min, y_max = self._bounds
        dx = max(x_min - x, 0, x - x_max)
        dy = max(y_min - y, 0, y - y_max)
        return np.sqrt(dx ** 2 + dy ** 2) > self._max_bounds_violation

    def _is_terminated(self, state_dict: Dict[str, Any]) -> bool:
        return self.coverage_map.get_coverage_rate() >= self._target_coverage

    def _is_truncated(self, state_dict: Dict[str, Any]) -> bool:
        if state_dict.get('collided', False) or state_dict.get('seafloor_collision', False):
            return True
        if self._check_bounds_violation(self.vehicle.position):
            return True
        return self._check_base_truncation()

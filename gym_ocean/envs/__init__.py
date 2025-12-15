"""
Gym-Ocean 环境模块

提供分任务的 Gymnasium 环境：
- PathFollowingEnv: 路径跟踪任务
- HoverEnv: 悬停/定点保持任务
- TrajectoryTrackingEnv: 轨迹跟踪任务
- DockingEnv: 对接任务
- AreaCoverageEnv: 区域覆盖任务
- DataCollectionEnv: 数据采集任务（前往传感器节点收集数据）

同时提供兼容工厂 AUVEnv(task=...)，便于沿用旧的创建方式。
"""

from typing import Type

from .area_coverage import AreaCoverageEnv, CoverageMap, CoverageMapConfig
from .base_env import BaseAUVEnv
from .data_collection import DataCollectionEnv, SensorNode, SensorNodeConfig
from .components import AutoThrustController, ThrustControlMode
from .docking import DockingEnv
from .hover import HoverEnv
from .path_following import (
    PathFollowingEnv,
    PathFollower,
    WaypointManager,
    generate_waypoints,
    WaypointConfig,
)
from .trajectory_tracking import (
    TrajectoryTrackingEnv,
    TrajectoryTracker,
    Trajectory,
    create_constant_velocity_trajectory,
)
from .terrain_following import TerrainFollowingEnv

__all__ = [
    # 基类
    'BaseAUVEnv',
    # 环境类
    'PathFollowingEnv',
    'HoverEnv',
    'TrajectoryTrackingEnv',
    'DockingEnv',
    'AreaCoverageEnv',
    'DataCollectionEnv',
    'TerrainFollowingEnv',
    # 兼容工厂
    'AUVEnv',
    # 推力控制
    'AutoThrustController',
    'ThrustControlMode',
    # 导航组件
    'PathFollower',
    'WaypointManager',
    'generate_waypoints',
    'WaypointConfig',
    'TrajectoryTracker',
    'Trajectory',
    'create_constant_velocity_trajectory',
    # 覆盖地图
    'CoverageMap',
    'CoverageMapConfig',
    # 数据采集
    'SensorNode',
    'SensorNodeConfig',
]

_TASK_ENV_MAP = {
    'path_following': PathFollowingEnv,
    'hover': HoverEnv,
    'trajectory_tracking': TrajectoryTrackingEnv,
    'docking': DockingEnv,
    'area_coverage': AreaCoverageEnv,
    'data_collection': DataCollectionEnv,
    'terrain_following': TerrainFollowingEnv,
}


def _resolve_env_cls(task: str) -> Type[BaseAUVEnv]:
    if task not in _TASK_ENV_MAP:
        available = list(_TASK_ENV_MAP.keys())
        raise ValueError(f"Unknown task '{task}'. Available: {available}")
    return _TASK_ENV_MAP[task]


class AUVEnv:
    """
    兼容工厂：根据 task 返回对应的任务环境实例。
    """

    def __new__(cls, *args, task: str = 'path_following', **kwargs):
        env_cls = _resolve_env_cls(task)
        kwargs.pop('task', None)
        return env_cls(*args, **kwargs)

    @classmethod
    def from_preset(cls, preset_name: str, task: str = 'path_following', **kwargs):
        env_cls = _resolve_env_cls(task)
        kwargs.pop('task', None)
        return env_cls.from_preset(preset_name, **kwargs)

"""
导航组件模块。

提供路径跟踪、轨迹跟踪和航点进度追踪等制导功能。

Subpackages:
    path_follower.py       — PathFollower: LOS 制导路径跟踪器
    path_progress_tracker.py — PathProgressTracker: 带航点管理器的进度追踪
    trajectory_tracker.py  — TrajectoryTracker: 时间参数化轨迹跟踪

设计说明：
    - 所有 tracker 均以 NED 坐标系计算误差
    - heading_error / pitch_error 相对于 LOS（视线）制导方向，而非路径切线方向
    - 支持 speed_control 模式（速度闭环，使 AUV 自适应巡航速度）
"""

from .path_follower import PathFollower
from .path_progress_tracker import PathProgressTracker
from .terrain_route import TerrainProgressTracker, TerrainRouteProfile
from .trajectory_tracker import TrajectoryTracker

__all__ = [
    'PathFollower',
    'PathProgressTracker',
    'TerrainProgressTracker',
    'TerrainRouteProfile',
    'TrajectoryTracker',
]

"""
Waypoint Navigation 环境模块。

提供逐航点导航（不依赖连续路径跟踪误差）的地形任务环境。
"""

from .env import WaypointNavigationEnv
from .rewards import WaypointNavigationReward

__all__ = [
    'WaypointNavigationEnv',
    'WaypointNavigationReward',
]

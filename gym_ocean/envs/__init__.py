"""
Gym-Ocean 环境模块

提供分任务的 Gymnasium 环境：
- PathFollowingEnv: 路径跟踪任务
- HoverEnv: 悬停/定点保持任务
- TrajectoryTrackingEnv: 轨迹跟踪任务
- DockingEnv: 对接任务
- DataCollectionEnv: 数据采集任务（前往传感器节点收集数据）
- TerrainFollowingEnv: 地形跟踪任务
- TerrainFollowingV2Env: 地形跟踪 v2 任务
- WaypointNavEnv: 航点导航任务（依次到达多个随机航点）
- DepthTrackingEnv: 深度跟踪任务（跟踪时变深度剖面）
- TargetTrackingEnv: 动态目标追踪任务

环境创建方式（推荐）：
1. Gymnasium 标准: gym.make('Ocean-PathFollowing-v0')
2. 直接实例化: PathFollowingEnv()
3. YAML 配置: Config.from_yaml('path_following/default')
"""

from .base_env import BaseAUVEnv
from .data_collection import DataCollectionEnv, SensorNode, SensorNodeConfig
from .components import AutoThrustController, ThrustControlMode
from .docking import DockingEnv
from .hover import HoverEnv
from .path_following import PathFollowingEnv
from .trajectory_tracking import TrajectoryTrackingEnv
from .terrain_following import TerrainFollowingEnv, TerrainFollowingV2Env
from .tidal_nav import TidalNavEnv
from .waypoint_nav import WaypointNavEnv
from .depth_tracking import DepthTrackingEnv
from .target_tracking import TargetTrackingEnv

# 导航组件
from .components.navigation import (
    PathFollower,
    TrajectoryTracker,
)
# 生成组件
from .components.generation import (
    Trajectory,
    generate_waypoints,
    generate_chain_waypoints,
)

__all__ = [
    # 基类
    'BaseAUVEnv',
    # 环境类（推荐直接使用）
    'PathFollowingEnv',
    'HoverEnv',
    'TrajectoryTrackingEnv',
    'DockingEnv',
    'DataCollectionEnv',
    'TerrainFollowingEnv',
    'TerrainFollowingV2Env',
    'TidalNavEnv',
    'WaypointNavEnv',
    'DepthTrackingEnv',
    'TargetTrackingEnv',
    # 推力控制
    'AutoThrustController',
    'ThrustControlMode',
    # 导航组件
    'PathFollower',
    'TrajectoryTracker',
    # 生成组件
    'Trajectory',
    'generate_waypoints',
    'generate_chain_waypoints',
    # 数据采集
    'SensorNode',
    'SensorNodeConfig',
]

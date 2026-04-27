"""
路径 / 航点 / 轨迹生成模块。

提供任务场景生成器：

- PathGenerator:        根据 YAML 配置生成 QPMI 等预定义路径
- generate_waypoints:   在给定边界内生成随机 3D 航点序列
- generate_terrain_following_waypoints: 沿地形起伏生成贴地航点
- generate_terrain_following_xy_waypoints: 生成 v2 地形跟踪水平路线
- Trajectory:           时间参数化的解析轨迹对象（正弦/椭圆等）
- generate_trajectory:  根据配置生成轨迹实例

注意：所有坐标均为 NED 坐标系。生成的路径/轨迹会做地形约束校验。
"""

from .path_generator import PathGenerator
from .waypoint_generator import (
    generate_waypoints,
    generate_terrain_following_waypoints,
    generate_terrain_following_xy_waypoints,
    generate_chain_waypoints,
)
from .trajectory_generator import Trajectory, generate_trajectory, TrajectoryConfig

__all__ = [
    'PathGenerator',
    'generate_waypoints',
    'generate_terrain_following_waypoints',
    'generate_terrain_following_xy_waypoints',
    'generate_chain_waypoints',
    'Trajectory',
    'generate_trajectory',
    'TrajectoryConfig',
]

"""
障碍物模型与生成模块。

障碍物模型：
- Obstacle:        基类，支持静态/移动障碍
- MovingObstacle:  可移动障碍，支持 CURRENT_DRIFT / CIRCULAR 等运动模式
- CapsuleObstacle: 胶囊形障碍（典型 AUV 外形）
- CylinderObstacle: 圆柱形障碍

生成器：
- ObstacleGenerator:   统一入口，支持 custom / random / preset 模式
- create_obstacles_on_path: 沿路径约束生成障碍
- create_random_obstacles:   在边界内随机散布障碍

所有障碍物在生成时自动保证与地形和 AUV 起始点不碰撞。
"""

from .models import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
    CapsuleObstacle,
    CylinderObstacle,
    create_obstacles_on_path,
    create_random_obstacles,
)
from .generator import ObstacleGenerator

__all__ = [
    'Obstacle',
    'MovingObstacle',
    'MovementPattern',
    'CapsuleObstacle',
    'CylinderObstacle',
    'create_obstacles_on_path',
    'create_random_obstacles',
    'ObstacleGenerator',
]

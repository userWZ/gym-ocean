"""
碰撞检测工具。

提供载具与障碍物 / 海底之间的几何碰撞检测和距离测量。
输出的 collision_info 是 step 中碰撞相关数据的唯一来源，
供 state_dict、ConstraintEvaluator、TerminationTracker 等消费。
"""

from typing import Any, Dict, List

import numpy as np


class CollisionDetector:
    """基于球体几何的碰撞检测器。

    每步调用 check_collisions 返回完整的碰撞与距离信息字典。
    """

    def __init__(self, vehicle_radius: float = 1.0):
        """
        Args:
            vehicle_radius: 载具安全半径 (m)。
        """
        self.vehicle_radius = vehicle_radius

    def check_collisions(
        self,
        vehicle_state: np.ndarray,
        obstacles: List[Any],
        terrain: Any = None,
    ) -> Dict[str, Any]:
        """检测载具与障碍物 / 海底的碰撞并返回距离信息。

        Returns:
            collision_info 字典，包含：
                collided             - 是否发生碰撞
                obstacle_id          - 碰撞障碍物索引（无碰撞为 None）
                contact_point        - 碰撞接触点（无碰撞为 None）
                penetration_depth    - 最大穿透深度
                closest_distance     - 到最近障碍物的中心距离
                min_obstacle_clearance - 载具中心到最近障碍物**表面**的距离
                seafloor_collision   - 是否撞击海底
                seafloor_clearance   - 载具到海底的净空距离
        """
        vehicle_position = vehicle_state[:3]

        info: Dict[str, Any] = {
            'collided': False,
            'obstacle_id': None,
            'contact_point': None,
            'penetration_depth': 0.0,
            'closest_distance': float('inf'),
            'min_obstacle_clearance': float('inf'),
            'seafloor_collision': False,
            'seafloor_clearance': float('inf'),
        }

        # 海底碰撞
        if terrain is not None:
            x, y, z = vehicle_position
            clearance = terrain.get_clearance(x, y, z)
            info['seafloor_clearance'] = clearance
            if clearance < self.vehicle_radius:
                info['collided'] = True
                info['seafloor_collision'] = True
                info['penetration_depth'] = self.vehicle_radius - clearance

        # 障碍物碰撞与距离
        for idx, obstacle in enumerate(obstacles):
            if not hasattr(obstacle, 'position'):
                continue

            obstacle_radius = getattr(obstacle, 'radius', 1.0)
            dist_vec = vehicle_position - obstacle.position
            center_dist = float(np.linalg.norm(dist_vec))
            surface_dist = center_dist - obstacle_radius

            if center_dist < info['closest_distance']:
                info['closest_distance'] = center_dist
            if surface_dist < info['min_obstacle_clearance']:
                info['min_obstacle_clearance'] = surface_dist

            collision_threshold = self.vehicle_radius + obstacle_radius
            if center_dist < collision_threshold:
                info['collided'] = True
                info['obstacle_id'] = idx
                info['penetration_depth'] = max(
                    info['penetration_depth'],
                    collision_threshold - center_dist,
                )
                if center_dist > 0:
                    direction = dist_vec / center_dist
                    info['contact_point'] = (
                        vehicle_position - direction * self.vehicle_radius)
                else:
                    info['contact_point'] = vehicle_position.copy()
                break

        return info

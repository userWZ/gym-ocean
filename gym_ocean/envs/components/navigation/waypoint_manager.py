"""
Waypoint management module.

Tracks progress through waypoint sequences.
"""

from typing import List, Optional

import numpy as np


class WaypointManager:
    """
    Manages waypoint sequences and progress tracking.
    
    Responsibilities:
    - Track current target waypoint
    - Detect waypoint passing
    - Compute completion metrics
    - Manage waypoint acceptance radius
    """
    
    def __init__(
        self,
        waypoints: np.ndarray,
        acceptance_radius: float = 5.0
    ):
        """
        Initialize waypoint manager.
        
        Args:
            waypoints: Nx3 array of waypoint positions
            acceptance_radius: Radius for waypoint acceptance (meters)
        """
        self.waypoints = np.array(waypoints)
        self.acceptance_radius = acceptance_radius
        
        self.n_waypoints = len(waypoints)
        self.current_waypoint_index = 0
        self.waypoints_passed = []
        self._path_us: Optional[np.ndarray] = None
        
    def reset(self, waypoints: Optional[np.ndarray] = None) -> None:
        """Reset waypoint manager."""
        if waypoints is not None:
            self.waypoints = np.array(waypoints)
            self.n_waypoints = len(waypoints)
        
        self.current_waypoint_index = 0
        self.waypoints_passed = []

    def set_path_us(self, path_us: np.ndarray) -> None:
        """设置各航点对应的路径参数 u 值（来自 QPMI.us）。"""
        self._path_us = np.asarray(path_us)

    def update(
        self,
        vehicle_position: np.ndarray,
        path_progress: Optional[float] = None
    ) -> dict:
        """
        Update waypoint tracking.

        航点推进判据（满足任一即推进）：
        1. 物理距离 < acceptance_radius（经典判据）
        2. path_progress 已超过下一个航点的 path-u 值（防止切弯道漏过航点）

        需要外部传入 path_progress 和调用 set_path_us() 才能启用判据 2。
        """
        while self.current_waypoint_index < self.n_waypoints:
            target_waypoint = self.waypoints[self.current_waypoint_index]
            distance_to_waypoint = np.linalg.norm(vehicle_position - target_waypoint)

            passed = False

            # 判据 1: 物理距离
            if distance_to_waypoint < self.acceptance_radius:
                passed = True

            # 判据 2: 路径进度超过航点（切弯道场景）
            if (not passed
                    and path_progress is not None
                    and self._path_us is not None
                    and self.current_waypoint_index < len(self._path_us)):
                wp_u = self._path_us[self.current_waypoint_index]
                if path_progress > wp_u + self.acceptance_radius * 0.5:
                    passed = True

            if passed:
                self.waypoints_passed.append(self.current_waypoint_index)
                self.current_waypoint_index += 1
            else:
                break

        all_waypoints_reached = self.current_waypoint_index >= self.n_waypoints

        return {
            'current_waypoint': self.current_waypoint_index,
            'waypoints_passed': len(self.waypoints_passed),
            'total_waypoints': self.n_waypoints,
            'all_reached': all_waypoints_reached,
            'completion_ratio': len(self.waypoints_passed) / max(1, self.n_waypoints),
        }
    
    def get_current_waypoint(self) -> Optional[np.ndarray]:
        """Get current target waypoint."""
        if self.current_waypoint_index < self.n_waypoints:
            return self.waypoints[self.current_waypoint_index]
        return None
    
    def get_next_waypoint(self) -> Optional[np.ndarray]:
        """Get next waypoint after current target."""
        next_index = self.current_waypoint_index + 1
        if next_index < self.n_waypoints:
            return self.waypoints[next_index]
        return None
    
    def get_distance_to_goal(self, vehicle_position: np.ndarray) -> float:
        """Get straight-line distance to final waypoint."""
        if self.n_waypoints > 0:
            final_waypoint = self.waypoints[-1]
            return np.linalg.norm(vehicle_position - final_waypoint)
        return 0.0
    
    def is_near_goal(self, vehicle_position: np.ndarray) -> bool:
        """Check if vehicle is near final waypoint."""
        distance = self.get_distance_to_goal(vehicle_position)
        return distance < self.acceptance_radius

"""
路径生成器。

将 PathConfig 转换为 QPMI 路径对象 + 航点数组。
地形约束和涡旋规避在生成后统一处理。
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ....config import PathConfig, BoundsConfig
from ....utils.QPMI import QPMI
from .waypoint_generator import generate_waypoints


class PathGenerator:
    """根据 PathConfig 生成 QPMI 路径和航点。"""

    def generate(
        self,
        config: PathConfig,
        terrain: Any,
        bounds: BoundsConfig,
        current: Any = None,
        rng: np.random.Generator = None,
    ) -> Tuple[Any, Optional[np.ndarray]]:
        """生成带有地形 / 涡旋约束的路径。

        Args:
            config: 路径配置。
            terrain: 地形对象（可为 None）。
            bounds: 边界配置。
            current: 洋流对象（可选，用于涡旋规避）。
            rng: Gymnasium np_random 生成器。

        Returns:
            (QPMI 路径对象, 航点数组)。
        """
        if rng is None:
            rng = np.random.default_rng()

        margin = 10.0
        spread = config.spread
        start_x = bounds.x_min + margin + spread * 0.1
        y_center = (bounds.y_min + bounds.y_max) / 2
        y_range = (bounds.y_max - bounds.y_min) * 0.3
        start_y = y_center + rng.uniform(-y_range / 2, y_range / 2)
        mid_depth = (config.depth_range[0] + config.depth_range[1]) / 2
        start_position = (start_x, start_y, mid_depth)

        if config.type == 'terrain_following':
            raise ValueError(
                "terrain_following path type should be handled by "
                "TerrainFollowingEnv directly, not via PathGenerator."
            )

        path, waypoints = self._generate_path(rng, config, start_position)

        if terrain is not None and waypoints is not None:
            waypoints = self._constrain_to_terrain(rng, waypoints, terrain, bounds)

        if current is not None and waypoints is not None:
            waypoints = self._constrain_to_eddies(waypoints, current, bounds)

        if waypoints is not None:
            path = QPMI(waypoints)

        return path, waypoints

    def _generate_path(
        self,
        rng: np.random.Generator,
        config: PathConfig,
        start_position: Tuple[float, float, float],
    ) -> Tuple[Any, Optional[np.ndarray]]:
        """根据 config.type 分发航点生成。"""
        path_type = config.type

        if path_type in ('hover', 'none'):
            return None, None

        if path_type in ('waypoints', 'custom'):
            if config.waypoints is None:
                raise ValueError("waypoints must be provided for type='waypoints'")
            waypoints = np.array(config.waypoints)
            return QPMI(waypoints), waypoints

        if path_type == 'straight' and config.waypoints is not None:
            waypoints = np.array(config.waypoints)
            return QPMI(waypoints), waypoints

        mode_map = {
            'straight': 'straight',
            'curved': 'curved',
            'helix': 'helix',
        }
        mode = mode_map.get(path_type, 'random')

        waypoints = generate_waypoints(
            rng,
            n_waypoints=config.n_waypoints,
            mode=mode,
            depth_range=config.depth_range,
            spread=config.spread,
            start_position=start_position,
            complexity=config.complexity,
        )
        return QPMI(waypoints), waypoints

    @staticmethod
    def _constrain_to_terrain(
        rng: np.random.Generator,
        waypoints: np.ndarray,
        terrain: Any,
        bounds: BoundsConfig,
        seafloor_margin: float = 5.0,
        surface_margin: float = 2.0,
        max_attempts: int = 10,
    ) -> np.ndarray:
        """确保航点在地形上方且不穿透海底。"""
        waypoints = waypoints.copy()

        for i in range(len(waypoints)):
            x, y, z = waypoints[i]
            seafloor_z = terrain.get_seafloor_z(x, y)
            z_min = seafloor_z + seafloor_margin
            z_max = bounds.z_max - surface_margin

            if z_min > z_max:
                best_x, best_y, best_z_min = x, y, z_min
                found_safe = False

                for attempt in range(max_attempts):
                    search_radius = 5.0 * (attempt + 1)
                    test_x = x + rng.uniform(-search_radius, search_radius)
                    test_y = y + rng.uniform(-search_radius, search_radius)
                    test_x = np.clip(test_x, bounds.x_min + 5, bounds.x_max - 5)
                    test_y = np.clip(test_y, bounds.y_min + 5, bounds.y_max - 5)

                    test_seafloor_z = terrain.get_seafloor_z(test_x, test_y)
                    test_z_min = test_seafloor_z + seafloor_margin

                    if test_z_min <= z_max:
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min
                        found_safe = True
                        break
                    elif test_z_min < best_z_min:
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min

                waypoints[i, 0] = best_x
                waypoints[i, 1] = best_y
                z_min = best_z_min
                z_max = bounds.z_max - surface_margin

                if not found_safe:
                    z_min = min(z_min, z_max)

            if z < z_min:
                waypoints[i, 2] = z_min
            elif z > z_max:
                waypoints[i, 2] = z_max

        return waypoints

    @staticmethod
    def _constrain_to_eddies(
        waypoints: np.ndarray,
        current: Any,
        bounds: BoundsConfig,
        safety_distance: float = 30.0,
        max_attempts: int = 10,
    ) -> np.ndarray:
        """确保航点远离涡旋中心。"""
        if not hasattr(current, 'is_safe_from_eddies'):
            return waypoints

        waypoints = waypoints.copy()
        n = len(waypoints)

        for i in range(n):
            if current.is_safe_from_eddies(waypoints[i], safety_distance):
                continue

            if i < n - 1:
                tangent = waypoints[i + 1] - waypoints[i]
            else:
                tangent = waypoints[i] - waypoints[i - 1]
            tangent_2d = tangent[:2]
            norm = np.linalg.norm(tangent_2d)
            if norm < 1e-8:
                tangent_2d = np.array([1.0, 0.0])
            else:
                tangent_2d = tangent_2d / norm
            perp = np.array([-tangent_2d[1], tangent_2d[0]])

            shifted = False
            for attempt in range(1, max_attempts + 1):
                offset = safety_distance * 0.5 * attempt
                for sign in (1.0, -1.0):
                    candidate = waypoints[i].copy()
                    candidate[0] += perp[0] * offset * sign
                    candidate[1] += perp[1] * offset * sign
                    candidate[0] = np.clip(
                        candidate[0], bounds.x_min + 5, bounds.x_max - 5)
                    candidate[1] = np.clip(
                        candidate[1], bounds.y_min + 5, bounds.y_max - 5)
                    if current.is_safe_from_eddies(candidate, safety_distance):
                        waypoints[i] = candidate
                        shifted = True
                        break
                if shifted:
                    break

        return waypoints

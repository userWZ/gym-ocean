"""
路径生成器。

将 PathConfig 转换为 QPMI 路径对象 + 航点数组。
地形约束和涡旋规避在生成后统一处理。

PathFollowingEnv 与 TerrainFollowingEnv 的区别：
- PathFollowingEnv 使用这里的通用 PathGenerator，适合固定深度/随机曲线路径；
- TerrainFollowingEnv 需要把 z 直接绑定到海底 clearance，因此绕过这里，
  直接调用 waypoint_generator 中的 terrain_following 生成函数。
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ....config import PathConfig, BoundsConfig
from ....utils.QPMI import QPMI
from .waypoint_generator import generate_waypoints


class PathGenerator:
    """根据 PathConfig 生成 QPMI 路径和航点。

    生成顺序是：先采样几何航点，再做地形/涡旋修正，最后重建 QPMI。
    重建很重要，因为航点被修正后原来的插值曲线已经不再准确。
    """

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
        # 正常由 env.reset(seed=...) 传入 self.np_random；这里的 fallback 仅供独立调试。
        if rng is None:
            rng = np.random.default_rng()

        # 起点靠近 x_min，但 y 在中线附近扰动，避免每次路径都从完全相同位置开始。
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

        # 先修地形，再修涡旋；涡旋修正只移动水平位置，可能仍保留原 z。
        if terrain is not None and waypoints is not None:
            waypoints = self._constrain_to_terrain(rng, waypoints, terrain, bounds)

        if current is not None and waypoints is not None:
            waypoints = self._constrain_to_eddies(waypoints, current, bounds)

        if waypoints is not None:
            # 约束修改了航点坐标，必须用修正后的 waypoints 重建 QPMI。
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
            # hover/none 没有参考路径，由对应任务环境自己定义目标。
            return None, None

        if path_type in ('waypoints', 'custom'):
            if config.waypoints is None:
                raise ValueError("waypoints must be provided for type='waypoints'")
            waypoints = np.array(config.waypoints)
            return QPMI(waypoints), waypoints

        if path_type == 'straight' and config.waypoints is not None:
            # straight + 显式 waypoints 表示用户希望使用给定直线路径。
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
                # 当前水平位置太浅，尝试在附近找一个可通航的 x/y。
                best_x, best_y, best_z_min = x, y, z_min
                found_safe = False

                for attempt in range(max_attempts):
                    # 搜索半径逐步扩大，优先保留路径局部几何形状。
                    search_radius = 5.0 * (attempt + 1)
                    test_x = x + rng.uniform(-search_radius, search_radius)
                    test_y = y + rng.uniform(-search_radius, search_radius)
                    test_x = np.clip(test_x, bounds.x_min + 5, bounds.x_max - 5)
                    test_y = np.clip(test_y, bounds.y_min + 5, bounds.y_max - 5)

                    test_seafloor_z = terrain.get_seafloor_z(test_x, test_y)
                    test_z_min = test_seafloor_z + seafloor_margin

                    if test_z_min <= z_max:
                        # 找到可容纳 seafloor_margin 的位置后立即使用。
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min
                        found_safe = True
                        break
                    elif test_z_min < best_z_min:
                        # 如果始终找不到完全安全位置，也保留相对更浅/更接近可行的位置。
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min

                waypoints[i, 0] = best_x
                waypoints[i, 1] = best_y
                z_min = best_z_min
                z_max = bounds.z_max - surface_margin

                if not found_safe:
                    # 退化场景：水体太浅时，把下界压到上界，避免 NaN/非法 box。
                    z_min = min(z_min, z_max)

            # 最终仅 clip z，尽量不改变 x/y 路径几何。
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

            # 沿路径法向左右平移航点，尽量保持路径前进方向不变。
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
                        # 找到第一个安全侧向偏移即可，避免过度扭曲路径。
                        waypoints[i] = candidate
                        shifted = True
                        break
                if shifted:
                    break

        return waypoints

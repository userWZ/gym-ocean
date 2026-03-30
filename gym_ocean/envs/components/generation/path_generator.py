
from typing import Any, Optional, Tuple
import numpy as np

from ....config import PathConfig, BoundsConfig
from ....utils.QPMI import QPMI
from .waypoint_generator import generate_waypoints, generate_terrain_following_waypoints

class PathGenerator:
    """
    生成环境的路径和航点。
    
    处理不同的路径生成策略 (random, straight, terrain-following)
    并执行地形和涡旋约束。
    """
    
    def generate(
        self,
        config: PathConfig,
        terrain: Any,
        bounds: BoundsConfig,
        current: Any = None,
    ) -> Tuple[Any, Optional[np.ndarray]]:
        """
        生成带有强制地形约束的路径。
        
        统一处理地形跟随路径（沿地形生成）
        和标准路径（生成后调整以避开地形）的逻辑。
        
        Args:
            config: 路径配置
            terrain: 地形对象 (可以为 None 但建议提供)
            bounds: 边界配置
            current: 洋流对象 (可选, 用于规避涡旋)
            
        Returns:
            Tuple: (QPMI 路径对象, 航点数组)
        """
        margin = 10.0
        spread = config.spread
        start_x = bounds.x_min + margin + spread * 0.1
        y_center = (bounds.y_min + bounds.y_max) / 2
        y_range = (bounds.y_max - bounds.y_min) * 0.3
        start_y = y_center + np.random.uniform(-y_range / 2, y_range / 2)
        mid_depth = (config.depth_range[0] + config.depth_range[1]) / 2
        start_position = (start_x, start_y, mid_depth)
        
        if config.type == 'terrain_following':
            raise ValueError(
                "terrain_following path type should be handled by "
                "TerrainFollowingEnv directly, not via PathGenerator."
            )

        path, waypoints = self._generate_path_simple(config, start_position)
        
        if terrain is not None and waypoints is not None:
            waypoints = self._constrain_waypoints_to_terrain(waypoints, terrain, bounds)

        if current is not None and waypoints is not None:
            waypoints = self._constrain_waypoints_to_eddies(waypoints, current, bounds)

        if waypoints is not None:
            path = QPMI(waypoints)
            
        return path, waypoints

    def _generate_path_simple(
        self,
        config: PathConfig,
        start_position: Tuple[float, float, float] = None
    ) -> Tuple[Any, Optional[np.ndarray]]:
        """
        根据配置生成路径 (无地形约束)。

        Returns:
            Tuple: (路径对象, 航点数组)
            对于 terrain_following 类型，返回 (None, None)，因为路径生成
            被推迟到地形可用之后。
        """
        path_type = config.type

        if path_type == 'hover' or path_type == 'none':
            return None, None

        if path_type == 'waypoints' or path_type == 'custom':
            # 使用提供的航点
            if config.waypoints is None:
                raise ValueError("waypoints must be provided for type='waypoints'")
            waypoints = np.array(config.waypoints)
            return QPMI(waypoints), waypoints

        elif path_type == 'straight':
            # 直线路径
            if config.waypoints is not None:
                waypoints = np.array(config.waypoints)
            else:
                waypoints = generate_waypoints(
                    n_waypoints=config.n_waypoints,
                    mode='straight',
                    depth_range=config.depth_range,
                    spread=config.spread,
                    start_position=start_position,
                )
            return QPMI(waypoints), waypoints

        elif path_type == 'curved':
            # S形曲线路径
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='curved',
                depth_range=config.depth_range,
                spread=config.spread,
                complexity=config.complexity,
                start_position=start_position,
            )
            return QPMI(waypoints), waypoints

        elif path_type == 'helix':
            # 螺旋路径
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='helix',
                depth_range=config.depth_range,
                spread=config.spread,
                start_position=start_position,
            )
            return QPMI(waypoints), waypoints

        else:  # 'random', 'random_3d' 或默认
            # 随机 3D 路径
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='random',
                depth_range=config.depth_range,
                spread=config.spread,
                start_position=start_position,
            )
            return QPMI(waypoints), waypoints

    def _constrain_waypoints_to_terrain(
        self,
        waypoints: np.ndarray,
        terrain: Any,
        bounds: BoundsConfig,
        seafloor_margin: float = 5.0,
        surface_margin: float = 2.0,
        max_attempts: int = 10
    ) -> np.ndarray:
        """
        确保航点在地形上方，不穿透海底。
        
        对于每个航点：
        1. 检查当前 z 是否在安全范围内
        2. 如果不安全，先尝试调整 z
        3. 如果 z 无法安全调整（空间不足），尝试微调 x, y 寻找更安全的位置
        """
        waypoints = waypoints.copy()

        for i in range(len(waypoints)):
            x, y, z = waypoints[i]

            # 获取该位置的海底深度
            seafloor_z = terrain.get_seafloor_z(x, y)

            # 计算安全深度范围
            z_min = seafloor_z + seafloor_margin  # 最深安全深度（离海底）
            z_max = bounds.z_max - surface_margin  # 最浅安全深度（离水面）

            # 检查是否有足够的安全空间
            if z_min > z_max:
                # 当前位置的地形太高，尝试寻找附近更安全的位置
                best_x, best_y, best_z_min = x, y, z_min
                found_safe = False
                
                for attempt in range(max_attempts):
                    # 在附近随机搜索
                    search_radius = 5.0 * (attempt + 1)  # 逐渐扩大搜索半径
                    test_x = x + np.random.uniform(-search_radius, search_radius)
                    test_y = y + np.random.uniform(-search_radius, search_radius)
                    
                    # 确保在边界内
                    test_x = np.clip(test_x, bounds.x_min + 5, bounds.x_max - 5)
                    test_y = np.clip(test_y, bounds.y_min + 5, bounds.y_max - 5)
                    
                    test_seafloor_z = terrain.get_seafloor_z(test_x, test_y)
                    test_z_min = test_seafloor_z + seafloor_margin
                    
                    if test_z_min <= z_max:
                        # 找到安全位置
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min
                        found_safe = True
                        break
                    elif test_z_min < best_z_min:
                        # 记录目前最好的位置
                        best_x, best_y, best_z_min = test_x, test_y, test_z_min
                
                # 使用找到的最佳位置
                waypoints[i, 0] = best_x
                waypoints[i, 1] = best_y
                z_min = best_z_min
                z_max = bounds.z_max - surface_margin
                
                if not found_safe:
                    # 如果仍然不安全，使用能得到的最安全深度
                    z_min = min(z_min, z_max)

            # 调整 z 到安全范围
            if z < z_min:
                waypoints[i, 2] = z_min
            elif z > z_max:
                waypoints[i, 2] = z_max

        return waypoints

    def _constrain_waypoints_to_eddies(
        self,
        waypoints: np.ndarray,
        current: Any,
        bounds: BoundsConfig,
        safety_distance: float = 30.0,
        max_attempts: int = 10,
    ) -> np.ndarray:
        """
        确保航点远离涡旋中心。

        对于每个不安全的航点，在垂直于路径方向的侧向上
        逐步偏移寻找安全位置。
        """
        if not hasattr(current, 'is_safe_from_eddies'):
            return waypoints

        waypoints = waypoints.copy()
        n = len(waypoints)

        for i in range(n):
            if current.is_safe_from_eddies(waypoints[i], safety_distance):
                continue

            # 计算航路段的切线方向，用于求垂直偏移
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
                    candidate[0] = np.clip(candidate[0], bounds.x_min + 5, bounds.x_max - 5)
                    candidate[1] = np.clip(candidate[1], bounds.y_min + 5, bounds.y_max - 5)
                    if current.is_safe_from_eddies(candidate, safety_distance):
                        waypoints[i] = candidate
                        shifted = True
                        break
                if shifted:
                    break

        return waypoints

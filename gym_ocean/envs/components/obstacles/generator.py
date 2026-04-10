
from typing import Any, Dict, List, Optional
import numpy as np

from ....config import ObstacleConfig, BoundsConfig
from .models import Obstacle, MovingObstacle, MovementPattern

__all__ = ['ObstacleGenerator']

class ObstacleGenerator:
    """
    生成环境障碍物。
    
    处理静态和移动障碍物的创建，确保它们
    遵循地形边界且不与路径目标重叠。
    """
    
    def generate(
        self,
        config: ObstacleConfig,
        *,
        bounds: BoundsConfig,
        terrain: Any,
        spawn_position: Optional[np.ndarray] = None,
        reference_path: Optional[Any] = None,
        reference_points: Optional[np.ndarray] = None,
    ) -> List[Any]:
        """
        生成障碍物，确保不穿透地形。
        
        默认生成移动障碍物（更符合海洋实际情况）。
        静态障碍物应通过地形特征实现（礁石等）。

        障碍物约束:
        1. 不能与目标重叠 (距离 > radius + 10m)
        2. 障碍物之间最小间距 3m
        3. 障碍物底部不能低于海底 (考虑地形)
        4. 障碍物不能与起点重叠

        Args:
            config: 障碍物配置
            bounds: 边界配置
            terrain: 地形对象
            spawn_position: 载具出生点，用于避免起点重叠
            reference_path: 任务参考路径/轨迹，用于 on_path 放置
            reference_points: 任务参考点集（航点/目标点等）

        Returns:
            障碍物列表（MovingObstacle 或 Obstacle）
        """
        # 如果提供了自定义障碍物，使用它们（优先）
        if config.custom_obstacles:
            obstacles = []
            for i, obs_def in enumerate(config.custom_obstacles):
                pos = np.array(obs_def['position'])
                radius = obs_def.get('radius', 5.0)

                # 检查并调整自定义障碍物位置（如果需要）
                if terrain is not None:
                    pos = self._adjust_obstacle_to_terrain(pos, radius, terrain, bounds)

                # 支持自定义障碍物的运动模式
                if obs_def.get('moving', config.moving):
                    obstacle = self._create_moving_obstacle(
                        pos, radius, i, obs_def, config, bounds
                    )
                else:
                    obstacle = Obstacle(pos, radius, obstacle_id=i)
                obstacles.append(obstacle)
            return obstacles

        # 确定障碍物数量
        if config.count is not None:
            n_obstacles = config.count
        else:
            preset_counts = {
                'none': 0,
                'sparse': 5,
                'dense': 15,
                'very_dense': 30,
            }
            n_obstacles = preset_counts.get(config.preset, 0)

        if n_obstacles == 0:
            return []

        # 计算移动障碍物数量
        n_moving = int(n_obstacles * config.moving_ratio) if config.moving else 0

        # 生成随机障碍物
        obstacles = []
        max_attempts = n_obstacles * 20
        obstacle_id = 0

        for _ in range(max_attempts):
            if len(obstacles) >= n_obstacles:
                break

            # 根据放置策略生成位置
            if config.placement == 'on_path' and reference_path is not None:
                pos = self._generate_obstacle_on_path(reference_path, config)
            elif config.placement == 'around_goal' and reference_points is not None:
                pos = self._generate_obstacle_around_goal(reference_points, config)
            else:
                pos = self._generate_random_obstacle_position(reference_points, config, bounds)

            # 生成半径
            radius = np.random.uniform(config.radius_min, config.radius_max)

            # 调整位置以满足地形约束
            if terrain is not None:
                pos = self._adjust_obstacle_to_terrain(pos, radius, terrain, bounds)
                if pos is None:
                    continue

            # 决定是否为移动障碍物
            is_moving = len(obstacles) < n_moving
            
            if is_moving:
                obstacle = self._create_moving_obstacle(
                    pos, radius, obstacle_id, {}, config, bounds
                )
            else:
                obstacle = Obstacle(pos, radius, obstacle_id=obstacle_id)

            # 检查重叠
            if not self._check_obstacle_overlap_extended(
                obstacle,
                obstacles,
                reference_path=reference_path,
                reference_points=reference_points,
                spawn_position=spawn_position,
                terrain=terrain,
            ):
                obstacles.append(obstacle)
                obstacle_id += 1

        return obstacles

    def _generate_obstacle_on_path(
        self,
        path: Any,
        config: ObstacleConfig
    ):
        """在路径附近生成障碍物位置。"""
        # 沿路径的随机位置（中间部分）
        u = np.random.uniform(0.3, 0.7) * path.length
        path_pos = path(u)

        # 路径偏移
        offset = np.random.uniform(-15, 15, 3)
        offset[2] = np.random.uniform(-5, 5)  # 较小的垂直偏移

        return path_pos + offset

    def _generate_obstacle_around_goal(
        self,
        waypoints: np.ndarray,
        config: ObstacleConfig
    ) -> np.ndarray:
        """在目标区域周围生成障碍物。"""
        goal = waypoints[-1]
        distance = np.random.uniform(10, 30)
        angle = np.random.uniform(0, 2 * np.pi)

        pos = goal + np.array([
            distance * np.cos(angle),
            distance * np.sin(angle),
            np.random.uniform(-5, 5)
        ])
        return pos

    def _generate_random_obstacle_position(
        self,
        waypoints: Optional[np.ndarray],
        config: ObstacleConfig,
        bounds: BoundsConfig
    ) -> np.ndarray:
        """使用边界生成随机障碍物位置。"""
        # 使用计算出的边界
        x_min, x_max = bounds.x_bounds
        y_min, y_max = bounds.y_bounds
        z_min, z_max = bounds.operational_z_range

        pos = np.array([
            np.random.uniform(x_min, x_max),
            np.random.uniform(y_min, y_max),
            np.random.uniform(z_min, z_max)
        ])
        return pos

    def _check_obstacle_overlap(
        self,
        new_obstacle: Any,
        existing: List[Any],
        reference_path: Any,
        reference_points: Optional[np.ndarray]
    ) -> bool:
        """检查障碍物是否与现有障碍物或任务关键点重叠。"""
        if reference_points is not None and len(reference_points) > 0:
            goal = reference_points[-1]
            if np.linalg.norm(goal - new_obstacle.position) < new_obstacle.radius + 10:
                return True

        for obs in existing:
            dist = np.linalg.norm(obs.position - new_obstacle.position)
            if dist < obs.radius + new_obstacle.radius + 3:
                return True

        return False

    def _create_moving_obstacle(
        self,
        position: np.ndarray,
        radius: float,
        obstacle_id: int,
        obs_def: Dict[str, Any],
        config: ObstacleConfig,
        bounds: BoundsConfig
    ) -> Any:
        """
        创建移动障碍物。
        
        根据配置随机选择运动模式：
        - RANDOM_WALK: 鱼群、海洋生物
        - CURRENT_DRIFT: 漂浮物、海藻
        - LINEAR: 其他船只（简单）
        - WAYPOINT_PATH: 其他船只（复杂路径）
        - OSCILLATING: 浮标
        """
        
        # 从自定义定义或随机选择运动模式
        pattern_str = obs_def.get('pattern', None)
        
        if pattern_str:
            try:
                pattern = MovementPattern(pattern_str)
            except ValueError:
                pattern = MovementPattern.RANDOM_WALK
        else:
            # 随机选择运动模式（权重分配）
            patterns = [
                (MovementPattern.RANDOM_WALK, 0.35),      # 鱼群
                (MovementPattern.CURRENT_DRIFT, 0.30),   # 漂浮物
                (MovementPattern.LINEAR, 0.20),          # 船只
                (MovementPattern.OSCILLATING, 0.15),     # 浮标
            ]
            weights = [p[1] for p in patterns]
            pattern = np.random.choice(
                [p[0] for p in patterns],
                p=weights
            )
        
        # 速度范围
        speed = obs_def.get('speed', np.random.uniform(0.3, config.max_speed))
        
        # 构建运动参数
        movement_params = obs_def.get('movement_params', {})
        
        if pattern == MovementPattern.RANDOM_WALK:
            movement_params.setdefault('change_interval', np.random.uniform(3.0, 8.0))
            
        elif pattern == MovementPattern.CURRENT_DRIFT:
            movement_params.setdefault('current_coupling', np.random.uniform(0.6, 1.0))
            # 小的基础漂移
            movement_params.setdefault('base_drift', np.random.uniform(-0.1, 0.1, 3))
            
        elif pattern == MovementPattern.LINEAR:
            # 随机方向
            if 'velocity' not in obs_def:
                direction = np.random.randn(3)
                direction[2] *= 0.3  # 减少垂直运动
                direction = direction / np.linalg.norm(direction)
                speed = speed * direction
            else:
                speed = np.array(obs_def['velocity'])
                
        elif pattern == MovementPattern.OSCILLATING:
            movement_params.setdefault('frequency', np.random.uniform(0.1, 0.3))
            # 振幅作为速度
            if not isinstance(speed, np.ndarray):
                amplitude = np.random.uniform(2, 8)
                speed = np.array([amplitude, 0, amplitude * 0.3])
                
        elif pattern == MovementPattern.WAYPOINT_PATH:
            if 'waypoints' not in movement_params:
                # 生成简单的来回路径
                offset = np.random.uniform(30, 60)
                direction = np.random.randn(2)
                direction = direction / np.linalg.norm(direction)
                wp1 = position.copy()
                wp2 = position.copy()
                wp2[0] += offset * direction[0]
                wp2[1] += offset * direction[1]
                movement_params['waypoints'] = [wp1.tolist(), wp2.tolist()]
            movement_params.setdefault('loop', True)
        
        return MovingObstacle(
            position=position,
            velocity=speed,
            radius=radius,
            obstacle_id=obstacle_id,
            movement_pattern=pattern,
            movement_params=movement_params
        )

    def _adjust_obstacle_to_terrain(
        self,
        pos: np.ndarray,
        radius: float,
        terrain: Any,
        bounds: BoundsConfig,
        seafloor_margin: float = 2.0
    ) -> Optional[np.ndarray]:
        """
        调整障碍物位置以确保不穿透地形。
        """
        x, y, z = pos

        # 获取该位置的海底深度
        seafloor_z = terrain.get_seafloor_z(x, y)

        # 障碍物底部不能低于海底 + margin
        min_z = seafloor_z + radius + seafloor_margin

        # 障碍物顶部不能高于水面
        max_z = bounds.z_max - radius - bounds.surface_margin

        # 如果无法放置（水太浅），返回 None
        if min_z > max_z:
            return None

        # 如果当前位置太深，抬升
        if z < min_z:
            z = min_z
        # 如果当前位置太浅，降低
        elif z > max_z:
            z = max_z

        return np.array([x, y, z])

    def _check_obstacle_overlap_extended(
        self,
        new_obstacle: Any,
        existing: List[Any],
        reference_path: Any,
        reference_points: Optional[np.ndarray],
        spawn_position: Optional[np.ndarray],
        terrain: Any,
    ) -> bool:
        """
        扩展的障碍物重叠检查，包括出生点检查。
        """
        if self._check_obstacle_overlap(new_obstacle, existing, reference_path, reference_points):
            return True

        if spawn_position is not None:
            dist_to_spawn = np.linalg.norm(np.asarray(spawn_position) - new_obstacle.position)
            if dist_to_spawn < new_obstacle.radius + 5:
                return True
        elif reference_points is not None and len(reference_points) > 0:
            start = reference_points[0]
            dist_to_start = np.linalg.norm(start - new_obstacle.position)
            if dist_to_start < new_obstacle.radius + 5:
                return True

        return False

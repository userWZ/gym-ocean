"""
World Generator for creating environment objects from WorldConfig.

Converts WorldConfig specifications into actual environment objects
(paths, obstacles, currents, terrain).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .world_config import (
    WorldConfig,
    PathConfig,
    OceanConfig,
    ObstacleConfig,
    TerrainConfig,
    BoundsConfig,
)


@dataclass
class GeneratedWorld:
    """Container for generated world objects."""
    path: Any  # QPMI path object
    obstacles: List[Any]  # List of Obstacle objects
    current: Any  # OceanEnvironment object
    terrain: Any  # Terrain object
    initial_state: np.ndarray  # Initial vehicle state
    bounds: BoundsConfig  # Computed bounds
    metadata: Dict[str, Any]  # Generation metadata


class WorldGenerator:
    """
    Generates environment objects from WorldConfig.

    This class bridges the gap between the high-level WorldConfig
    specification and the actual environment objects needed for
    simulation.
    """

    def __init__(self, base_config: Optional[Dict[str, Any]] = None):
        """
        Initialize the generator.

        Args:
            base_config: Base environment configuration (for default values)
        """
        self.base_config = base_config or {}

    def generate(self, world_config: WorldConfig) -> GeneratedWorld:
        """
        Generate world objects from configuration.

        生成顺序和约束检查:
        1. Path → Bounds (航点决定边界)
           - 对于 terrain_following 模式，先生成临时边界
        2. Terrain (使用边界)
        3. Path 约束调整 (确保航点在地形上方)
           - 对于 terrain_following 模式，在此阶段生成贴地路径
        4. Obstacles (考虑地形约束)
        5. Ocean/Eddy (考虑地形深度、障碍物位置)
        6. Initial State + 验证

        Args:
            world_config: World configuration

        Returns:
            GeneratedWorld with all environment objects
        """
        from ...utils.QPMI import QPMI
        from ..path_following.navigation import generate_terrain_following_waypoints

        # Set random seed if specified
        if world_config.seed is not None:
            np.random.seed(world_config.seed)

        # Create bounds config from base_config
        bounds = BoundsConfig.from_config(self.base_config)

        # Check if terrain_following mode
        is_terrain_following = (
            world_config.path.type == 'terrain_following' or 
            world_config.path.terrain_following
        )

        # Phase 1: Generate path first (needed for bounds computation)
        path, waypoints = self._generate_path(world_config.path)

        # Phase 2: Compute bounds based on path type
        path_type = world_config.path.type
        if is_terrain_following:
            # For terrain_following, use spread to estimate bounds
            spread = world_config.path.spread
            bounds.x_min = -bounds.margin_x
            bounds.x_max = spread + bounds.margin_x
            bounds.y_min = -bounds.margin_y
            bounds.y_max = bounds.margin_y
        elif path_type == 'hover' and world_config.path.hover_position is not None:
            hover_pos = np.array(world_config.path.hover_position)
            bounds.compute_from_center(hover_pos)
        elif waypoints is not None and len(waypoints) == 2:
            bounds.compute_from_two_points(waypoints[0], waypoints[-1])
        elif waypoints is not None:
            bounds.compute_from_points(waypoints)

        # Phase 3: Generate terrain using computed bounds
        terrain = self._generate_terrain(world_config.terrain, bounds)

        # Phase 4: Handle terrain_following or constrain waypoints to terrain
        if is_terrain_following and terrain is not None:
            # Generate terrain-following waypoints
            waypoints = generate_terrain_following_waypoints(
                terrain=terrain,
                n_waypoints=world_config.path.n_waypoints,
                spread=world_config.path.spread,
                clearance_range=world_config.path.clearance_range,
                lateral_variation=world_config.path.lateral_variation,
                complexity=world_config.path.complexity,
                seed=world_config.seed,
            )
            path = QPMI(waypoints)
            # Update bounds based on actual waypoints
            bounds.compute_from_points(waypoints)
        elif terrain is not None and waypoints is not None:
            # Standard mode: constrain waypoints to terrain
            waypoints = self._constrain_waypoints_to_terrain(waypoints, terrain, bounds)
            # Regenerate path with constrained waypoints
            path = QPMI(waypoints)

        # Phase 5: Generate obstacles with terrain constraint
        obstacles = self._generate_obstacles_with_terrain(
            world_config.obstacles, path, waypoints, bounds, terrain
        )

        # Phase 6: Generate ocean current with constraints
        # 涡流需要考虑: 地形深度、障碍物位置、AUV初始位置
        initial_auv_pos = waypoints[0] if waypoints is not None else np.array([0, 0, -10])
        current = self._generate_current_with_constraints(
            world_config.ocean, bounds, terrain, obstacles, initial_auv_pos
        )

        # Phase 7: Generate and validate initial state
        initial_state = self._generate_initial_state(path, waypoints, world_config)
        self._validate_initial_state(initial_state, bounds, obstacles, terrain)

        # Metadata
        metadata = {
            'path_type': world_config.path.type,
            'terrain_following': is_terrain_following,
            'ocean_preset': world_config.ocean.preset,
            'obstacles_preset': world_config.obstacles.preset,
            'terrain_preset': world_config.terrain.preset,
            'n_obstacles': len(obstacles),
            'n_waypoints': len(waypoints) if waypoints is not None else 0,
            'seed': world_config.seed,
            'bounds': bounds.to_dict(),
            'constraints_applied': {
                'waypoints_terrain_constrained': terrain is not None,
                'obstacles_terrain_constrained': terrain is not None,
                'eddy_constraints_applied': True,
            },
        }

        return GeneratedWorld(
            path=path,
            obstacles=obstacles,
            current=current,
            terrain=terrain,
            initial_state=initial_state,
            bounds=bounds,
            metadata=metadata
        )

    def _generate_path(
        self,
        config: PathConfig
    ) -> Tuple[Any, Optional[np.ndarray]]:
        """
        Generate path from configuration.

        Returns:
            Tuple of (path_object, waypoints_array)
            For terrain_following type, returns (None, None) as path generation
            is deferred until after terrain is available.
        """
        from ...utils.QPMI import QPMI
        from ..path_following.navigation import generate_waypoints

        path_type = config.type

        # terrain_following mode: defer path generation until terrain is available
        if path_type == 'terrain_following' or config.terrain_following:
            # Return None to indicate deferred generation
            return None, None

        if path_type == 'hover':
            # Hover task - create minimal path from hover position
            hover_pos = config.hover_position
            if hover_pos is None:
                hover_pos = [0.0, 0.0, -10.0]
            hover_pos = np.array(hover_pos)

            # Create minimal valid path
            waypoints = np.array([
                hover_pos,
                hover_pos + [10, 0, 0],
                hover_pos + [20, 10, 0],
            ])
            return QPMI(waypoints), waypoints

        elif path_type == 'waypoints' or path_type == 'custom':
            # Use provided waypoints
            if config.waypoints is None:
                raise ValueError("waypoints must be provided for type='waypoints'")
            waypoints = np.array(config.waypoints)
            return QPMI(waypoints), waypoints

        elif path_type == 'straight':
            # Straight line path
            if config.waypoints is not None:
                waypoints = np.array(config.waypoints)
            else:
                waypoints = generate_waypoints(
                    n_waypoints=config.n_waypoints,
                    mode='straight',
                    depth_range=config.depth_range,
                    spread=config.spread,
                )
            return QPMI(waypoints), waypoints

        elif path_type == 'curved':
            # Curved S-curve path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='curved',
                depth_range=config.depth_range,
                spread=config.spread,
                complexity=config.complexity,
            )
            return QPMI(waypoints), waypoints

        elif path_type == 'helix':
            # Helical path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='helix',
                depth_range=config.depth_range,
                spread=config.spread,
            )
            return QPMI(waypoints), waypoints

        else:  # 'random', 'random_3d' or default
            # Random 3D path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='random',
                depth_range=config.depth_range,
                spread=config.spread,
            )
            return QPMI(waypoints), waypoints

    def _constrain_waypoints_to_terrain(
        self,
        waypoints: np.ndarray,
        terrain: Any,
        bounds: BoundsConfig,
        seafloor_margin: float = 5.0,
        surface_margin: float = 2.0
    ) -> np.ndarray:
        """
        确保航点在地形上方，不穿透海底。

        对于每个航点，检查其深度是否在地形安全范围内。
        如果航点太深（接近或低于海底），则将其抬升到安全高度。

        Args:
            waypoints: 原始航点数组 (n, 3)
            terrain: 地形对象
            bounds: 边界配置
            seafloor_margin: 距海底最小安全距离 (m)
            surface_margin: 距水面最小安全距离 (m)

        Returns:
            调整后的航点数组
        """
        waypoints = waypoints.copy()

        for i in range(len(waypoints)):
            x, y, z = waypoints[i]

            # 获取该位置的海底深度
            seafloor_z = terrain.get_seafloor_z(x, y)

            # 计算安全深度范围
            z_min = seafloor_z + seafloor_margin  # 最深安全深度
            z_max = bounds.z_surface - surface_margin  # 最浅安全深度

            # 如果航点太深，抬升到安全高度
            if z < z_min:
                waypoints[i, 2] = z_min
            # 如果航点太浅，降低到安全深度
            elif z > z_max:
                waypoints[i, 2] = z_max

        return waypoints

    def _generate_obstacle_on_path(
        self,
        path: Any,
        config: ObstacleConfig
    ) -> np.ndarray:
        """Generate obstacle position near path."""
        # Random position along path (middle section)
        u = np.random.uniform(0.3, 0.7) * path.length
        path_pos = path(u)

        # Offset from path
        offset = np.random.uniform(-15, 15, 3)
        offset[2] = np.random.uniform(-5, 5)  # Smaller vertical offset

        return path_pos + offset

    def _generate_obstacle_around_goal(
        self,
        waypoints: np.ndarray,
        config: ObstacleConfig
    ) -> np.ndarray:
        """Generate obstacle around goal area."""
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
        """Generate random obstacle position using bounds."""
        # Use computed bounds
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
        path: Any,
        waypoints: Optional[np.ndarray]
    ) -> bool:
        """Check if obstacle overlaps with existing obstacles or goal."""
        # Check goal overlap
        if waypoints is not None:
            goal = waypoints[-1]
            if np.linalg.norm(goal - new_obstacle.position) < new_obstacle.radius + 10:
                return True

        # Check existing obstacles
        for obs in existing:
            dist = np.linalg.norm(obs.position - new_obstacle.position)
            if dist < obs.radius + new_obstacle.radius + 3:
                return True

        return False

    def _generate_obstacles_with_terrain(
        self,
        config: ObstacleConfig,
        path: Any,
        waypoints: Optional[np.ndarray],
        bounds: BoundsConfig,
        terrain: Any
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
            path: 路径对象
            waypoints: 航点数组
            bounds: 边界配置
            terrain: 地形对象

        Returns:
            障碍物列表（MovingObstacle 或 Obstacle）
        """
        from ...environment.obstacles import Obstacle, MovingObstacle, MovementPattern

        # Use custom obstacles if provided (takes priority)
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

        # Determine number of obstacles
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

        # Generate random obstacles
        obstacles = []
        max_attempts = n_obstacles * 20
        obstacle_id = 0

        for _ in range(max_attempts):
            if len(obstacles) >= n_obstacles:
                break

            # Generate position based on placement strategy
            if config.placement == 'on_path' and path is not None:
                pos = self._generate_obstacle_on_path(path, config)
            elif config.placement == 'around_goal' and waypoints is not None:
                pos = self._generate_obstacle_around_goal(waypoints, config)
            else:
                pos = self._generate_random_obstacle_position(waypoints, config, bounds)

            # Generate radius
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

            # Check overlap
            if not self._check_obstacle_overlap_extended(
                obstacle, obstacles, path, waypoints, terrain
            ):
                obstacles.append(obstacle)
                obstacle_id += 1

        return obstacles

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
        
        Args:
            position: 初始位置
            radius: 半径
            obstacle_id: ID
            obs_def: 自定义障碍物定义（可为空）
            config: 障碍物配置
            bounds: 边界配置
            
        Returns:
            MovingObstacle 实例
        """
        from ...environment.obstacles import MovingObstacle, MovementPattern
        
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

        Args:
            pos: 原始位置
            radius: 障碍物半径
            terrain: 地形对象
            bounds: 边界配置
            seafloor_margin: 距海底最小安全距离

        Returns:
            调整后的位置，如果无法调整则返回 None
        """
        x, y, z = pos

        # 获取该位置的海底深度
        seafloor_z = terrain.get_seafloor_z(x, y)

        # 障碍物底部不能低于海底 + margin
        min_z = seafloor_z + radius + seafloor_margin

        # 障碍物顶部不能高于水面
        max_z = bounds.z_surface - radius - bounds.surface_margin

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
        path: Any,
        waypoints: Optional[np.ndarray],
        terrain: Any
    ) -> bool:
        """
        扩展的障碍物重叠检查，包括起点检查。

        Args:
            new_obstacle: 新障碍物
            existing: 已有障碍物列表
            path: 路径对象
            waypoints: 航点数组
            terrain: 地形对象

        Returns:
            True 如果有重叠/冲突
        """
        # 基本检查
        if self._check_obstacle_overlap(new_obstacle, existing, path, waypoints):
            return True

        # 检查与起点的距离
        if waypoints is not None and len(waypoints) > 0:
            start = waypoints[0]
            dist_to_start = np.linalg.norm(start - new_obstacle.position)
            if dist_to_start < new_obstacle.radius + 5:  # 起点周围 5m 安全距离
                return True

        return False

    def _generate_current_with_constraints(
        self,
        config: OceanConfig,
        bounds: BoundsConfig,
        terrain: Any,
        obstacles: List[Any],
        initial_auv_pos: np.ndarray
    ) -> Any:
        """
        生成海流环境，涡流需要满足以下约束:

        1. 涡流深度范围与地形配合
        2. 涡流不能在障碍物附近
        3. 涡流不能在 AUV 初始位置附近
        4. 涡流之间保持合理间距（避免过密）
        5. 涡流密度不能过高，确保任务可完成

        Args:
            config: 海流配置
            bounds: 边界配置
            terrain: 地形对象
            obstacles: 障碍物列表
            initial_auv_pos: AUV 初始位置

        Returns:
            OceanEnvironment 对象
        """
        from ...environment.ocean import OceanEnvironment
        from ...environment.ocean.configs import (
            get_ocean_preset,
            OceanConfig as FullOceanConfig,
            EddyFieldConfig,
            EddyConfig,
        )

        # Get base preset config
        preset = config.preset
        ocean_config = get_ocean_preset(preset)

        # 如果涡流未启用，直接返回
        if not ocean_config.eddy_field.enabled:
            return OceanEnvironment(config=ocean_config)

        # 计算地形约束的深度范围
        if terrain is not None:
            # 获取地形的最深点
            min_seafloor_z = terrain.min_seafloor_z
            # 涡流深度范围应该在水面和海底之间
            eddy_depth_range = (min_seafloor_z + 5.0, bounds.z_surface - 2.0)
        else:
            eddy_depth_range = (bounds.z_seafloor + 5.0, bounds.z_surface - 2.0)

        # 计算约束后的涡流
        constrained_eddies = self._generate_constrained_eddies(
            ocean_config.eddy_field,
            bounds,
            obstacles,
            initial_auv_pos,
            eddy_depth_range
        )

        # 创建新的涡流场配置
        new_eddy_config = EddyFieldConfig(
            enabled=True,
            model=ocean_config.eddy_field.model,
            count=0,  # 使用固定的 eddies 列表
            strength_range=ocean_config.eddy_field.strength_range,
            radius_range=ocean_config.eddy_field.radius_range,
            eddies=constrained_eddies if constrained_eddies else None,
            cutoff_factor=ocean_config.eddy_field.cutoff_factor,
        )

        # 如果没有有效的涡流，禁用涡流场
        if not constrained_eddies:
            new_eddy_config.enabled = False

        # 创建新的海流配置
        new_ocean_config = FullOceanConfig(
            mean_current=ocean_config.mean_current,
            eddy_field=new_eddy_config,
            turbulence=ocean_config.turbulence,
            seed=ocean_config.seed,
            dt=ocean_config.dt,
            bounds=(bounds.x_bounds, bounds.y_bounds),
        )

        return OceanEnvironment(config=new_ocean_config)

    def _generate_constrained_eddies(
        self,
        eddy_config: Any,
        bounds: BoundsConfig,
        obstacles: List[Any],
        initial_auv_pos: np.ndarray,
        depth_range: Tuple[float, float],
        auv_safety_distance: float = 30.0,
        obstacle_safety_distance: float = 20.0,
        min_eddy_separation_factor: float = 2.5,
        max_eddy_density: float = 0.0001,  # 每平方米最多涡流数
    ) -> List[Any]:
        """
        生成满足约束条件的涡流列表。

        约束条件:
        1. 涡流中心不能在 AUV 初始位置附近 (auv_safety_distance)
        2. 涡流中心不能在障碍物附近 (obstacle_safety_distance)
        3. 涡流之间间距 >= min_eddy_separation_factor * (r1 + r2)
        4. 总涡流数量受区域面积限制 (max_eddy_density)
        5. 涡流深度范围适配地形

        Args:
            eddy_config: 涡流场配置
            bounds: 边界配置
            obstacles: 障碍物列表
            initial_auv_pos: AUV 初始位置
            depth_range: 涡流深度范围 (z_min, z_max)
            auv_safety_distance: 距 AUV 初始位置最小距离
            obstacle_safety_distance: 距障碍物最小距离
            min_eddy_separation_factor: 涡流间距因子
            max_eddy_density: 最大涡流密度

        Returns:
            EddyConfig 列表
        """
        from ...environment.ocean.configs import EddyConfig

        # 如果配置了固定涡流，验证并返回
        if eddy_config.eddies is not None:
            return self._validate_fixed_eddies(
                eddy_config.eddies,
                obstacles,
                initial_auv_pos,
                depth_range,
                auv_safety_distance,
                obstacle_safety_distance
            )

        # 计算区域面积和最大涡流数
        x_min, x_max = bounds.x_bounds
        y_min, y_max = bounds.y_bounds
        area = (x_max - x_min) * (y_max - y_min)

        # 限制涡流数量（避免过密）
        max_count = max(1, int(area * max_eddy_density))
        target_count = min(eddy_config.count, max_count)

        if target_count == 0:
            return []

        eddies = []
        max_radius = eddy_config.radius_range[1]
        margin = max_radius * 1.5

        # 提取障碍物位置用于快速检查
        obstacle_positions = []
        for obs in obstacles:
            if hasattr(obs, 'position'):
                obstacle_positions.append(obs.position[:2])

        for _ in range(target_count):
            for attempt in range(100):  # 增加尝试次数
                # 随机参数
                radius = np.random.uniform(*eddy_config.radius_range)
                strength = np.random.uniform(*eddy_config.strength_range)
                rotation = np.random.choice([-1, 1])

                # 随机位置（带边界 margin）
                x = np.random.uniform(x_min + margin, x_max - margin)
                y = np.random.uniform(y_min + margin, y_max - margin)
                center = np.array([x, y])

                # 检查与 AUV 初始位置的距离
                dist_to_auv = np.linalg.norm(center - initial_auv_pos[:2])
                if dist_to_auv < auv_safety_distance:
                    continue

                # 检查与障碍物的距离
                too_close_to_obstacle = False
                for obs_pos in obstacle_positions:
                    if np.linalg.norm(center - obs_pos) < obstacle_safety_distance + radius:
                        too_close_to_obstacle = True
                        break
                if too_close_to_obstacle:
                    continue

                # 检查与已有涡流的间距
                too_close_to_eddy = False
                for existing in eddies:
                    dist = np.linalg.norm(center - existing.center)
                    min_separation = min_eddy_separation_factor * (radius + existing.radius)
                    if dist < min_separation:
                        too_close_to_eddy = True
                        break
                if too_close_to_eddy:
                    continue

                # 所有约束都满足，添加涡流
                eddy = EddyConfig(
                    center=center,
                    strength=strength,
                    radius=radius,
                    rotation=rotation,
                    depth_range=depth_range,
                )
                eddies.append(eddy)
                break

        return eddies

    def _validate_fixed_eddies(
        self,
        eddies: List[Any],
        obstacles: List[Any],
        initial_auv_pos: np.ndarray,
        depth_range: Tuple[float, float],
        auv_safety_distance: float,
        obstacle_safety_distance: float
    ) -> List[Any]:
        """
        验证并调整固定配置的涡流。

        对于配置文件中指定的固定涡流，检查约束并过滤不合适的。

        Args:
            eddies: 原始涡流列表
            obstacles: 障碍物列表
            initial_auv_pos: AUV 初始位置
            depth_range: 涡流深度范围
            auv_safety_distance: 距 AUV 最小距离
            obstacle_safety_distance: 距障碍物最小距离

        Returns:
            过滤后的涡流列表
        """
        from ...environment.ocean.configs import EddyConfig

        validated = []
        obstacle_positions = [obs.position[:2] for obs in obstacles if hasattr(obs, 'position')]

        for eddy in eddies:
            center = eddy.center

            # 检查与 AUV 的距离
            if np.linalg.norm(center - initial_auv_pos[:2]) < auv_safety_distance:
                continue

            # 检查与障碍物的距离
            too_close = False
            for obs_pos in obstacle_positions:
                if np.linalg.norm(center - obs_pos) < obstacle_safety_distance:
                    too_close = True
                    break
            if too_close:
                continue

            # 更新深度范围
            new_eddy = EddyConfig(
                center=eddy.center,
                strength=eddy.strength,
                radius=eddy.radius,
                rotation=eddy.rotation,
                depth_range=depth_range,
            )
            validated.append(new_eddy)

        return validated

    def _generate_terrain(
        self,
        config: TerrainConfig,
        bounds: BoundsConfig
    ) -> Any:
        """Generate terrain from configuration using BoundsConfig."""
        if config.preset is None:
            return None

        from ...environment.terrain import Terrain, TerrainPresets

        # Use bounds from BoundsConfig
        x_bounds = bounds.x_bounds
        y_bounds = bounds.y_bounds
        resolution = config.resolution

        # Use seafloor_z from config if specified, otherwise from bounds
        seafloor_z = config.seafloor_z if config.seafloor_z != -50.0 else bounds.z_seafloor

        # Load from file if data source specified
        if config.data_source is not None:
            if config.lon_bounds is not None and config.lat_bounds is not None:
                return Terrain.from_gebco(
                    filepath=config.data_source,
                    lon_bounds=config.lon_bounds,
                    lat_bounds=config.lat_bounds,
                    resolution=resolution
                )
            else:
                return Terrain.from_file(config.data_source, x_bounds, y_bounds)

        # Generate based on preset
        preset = config.preset.lower()

        if preset == 'flat':
            return Terrain.generate_flat(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=seafloor_z,
                resolution=resolution
            )

        elif preset == 'slope':
            return Terrain.generate_slope(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                shallow_z=config.shallow_z,
                deep_z=config.deep_z,
                direction=config.slope_direction,
                resolution=resolution
            )

        elif preset == 'seamount':
            return TerrainPresets.seamount_chain(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=seafloor_z,
                resolution=resolution
            )

        elif preset == 'canyon':
            return TerrainPresets.submarine_canyon(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=seafloor_z,
                resolution=resolution
            )

        elif preset == 'ridge':
            return TerrainPresets.mid_ocean_ridge(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=seafloor_z,
                resolution=resolution
            )

        elif preset == 'coastal':
            return TerrainPresets.coastal_waters(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                shore_z=config.shallow_z,
                offshore_z=config.deep_z,
                resolution=resolution
            )

        elif preset == 'abyssal':
            return TerrainPresets.abyssal_plain(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=seafloor_z,
                resolution=resolution
            )

        elif preset in ['hills', 'complex']:
            terrain = TerrainPresets.complex(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=seafloor_z,
                resolution=resolution
            )

        elif preset == 'rocky':
            # 岩石地形 - 平坦基础 + 岩石特征
            from ...environment.terrain import TerrainGenerator
            terrain = Terrain.generate_flat(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=seafloor_z,
                resolution=resolution
            )
            rock_cfg = config.rock_features or {}
            terrain = (
                TerrainGenerator(terrain)
                .add_rocks(
                    n_rocks=rock_cfg.get('count', 15),
                    height_range=tuple(rock_cfg.get('height_range', [3.0, 12.0])),
                    radius_range=tuple(rock_cfg.get('radius_range', [5.0, 15.0])),
                )
                .add_noise(amplitude=config.noise_amplitude)
                .build()
            )

        elif preset == 'custom' and config.features is not None:
            terrain = Terrain.generate_with_features(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=seafloor_z,
                features=config.features,
                resolution=resolution,
                noise_amplitude=config.noise_amplitude
            )

        else:
            # Default to flat terrain
            terrain = Terrain.generate_flat(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=seafloor_z,
                resolution=resolution
            )

        # 如果配置了岩石特征，添加到地形上
        if config.rock_features is not None and preset != 'rocky':
            from ...environment.terrain import TerrainGenerator
            rock_cfg = config.rock_features
            terrain = (
                TerrainGenerator(terrain)
                .add_rocks(
                    n_rocks=rock_cfg.get('count', 10),
                    height_range=tuple(rock_cfg.get('height_range', [3.0, 10.0])),
                    radius_range=tuple(rock_cfg.get('radius_range', [5.0, 12.0])),
                )
                .build()
            )

        return terrain

    def _generate_initial_state(
        self,
        path: Any,
        waypoints: Optional[np.ndarray],
        world_config: WorldConfig
    ) -> np.ndarray:
        """Generate initial vehicle state."""
        initial_state = np.zeros(12)

        if world_config.path.type == 'hover' and world_config.path.hover_position:
            # Start at hover position
            pos = np.array(world_config.path.hover_position)
            initial_state[0:3] = pos
        elif waypoints is not None and len(waypoints) > 0:
            # Start at first waypoint
            initial_state[0:3] = waypoints[0]

            # Orient towards second waypoint if available
            if len(waypoints) > 1 and path is not None:
                heading, pitch = path.get_direction_angles(0.0)
                initial_state[4] = pitch  # pitch
                initial_state[5] = heading  # yaw
        else:
            initial_state[0:3] = [0, 0, -10]

        # Small initial forward velocity
        initial_state[6] = 0.5  # u

        return initial_state

    def _validate_initial_state(
        self,
        state: np.ndarray,
        bounds: BoundsConfig,
        obstacles: List[Any],
        terrain: Any
    ) -> None:
        """确保初始位姿不与障碍/地形/水面冲突并位于安全水柱内。"""
        if state.shape[0] < 3 or not np.isfinite(state[:3]).all():
            raise ValueError("Initial state position must contain 3 finite values.")

        position = state[:3]
        z_min, z_max = bounds.operational_z_range
        if position[2] < z_min or position[2] > z_max:
            raise ValueError(
                f"Initial depth {position[2]:.2f} outside operational range [{z_min}, {z_max}]."
            )

        safety_radius = 1.0
        vehicle_cfg = self.base_config.get('vehicle') if isinstance(self.base_config, dict) else None
        if isinstance(vehicle_cfg, dict):
            safety_radius = float(vehicle_cfg.get('safety_radius', safety_radius))

        for obs in obstacles:
            if not hasattr(obs, 'position'):
                continue
            distance = np.linalg.norm(position - obs.position) - getattr(obs, 'radius', 0.0)
            if distance < safety_radius:
                raise ValueError(
                    f"Initial position {position} overlaps obstacle (clearance {distance:.2f} < safety radius {safety_radius})."
                )

        if terrain is not None and hasattr(terrain, 'get_clearance'):
            clearance = terrain.get_clearance(position[0], position[1], position[2])
            if clearance < safety_radius:
                raise ValueError(
                    f"Initial position too close to seafloor (clearance {clearance:.2f} < safety radius {safety_radius})."
                )

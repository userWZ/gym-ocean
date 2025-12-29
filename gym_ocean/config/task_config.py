"""
Task-specific configuration for AUV environments.

任务配置与环境配置分离：
- EnvironsConfig: 海洋环境基础（地形、洋流、边界）
- TaskConfig: 任务相关元素（路径、障碍物、目标点等）

这种分离使得：
1. 同一海洋环境可用于不同任务
2. 任务配置更清晰，职责明确
3. 便于扩展新任务类型
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class PathConfig:
    """Configuration for path/trajectory generation."""

    # Path type: 'straight', 'curved', 'random_3d', 'custom', 'waypoints', 'terrain_following', 'none'
    type: str = 'random_3d'

    # Number of waypoints (for random generation)
    n_waypoints: int = 10

    # Custom waypoints (if type='waypoints' or 'custom')
    waypoints: Optional[List[List[float]]] = None

    # Path complexity (affects curvature for random paths)
    complexity: str = 'medium'  # 'simple', 'medium', 'complex'

    # Depth range for random generation
    depth_range: tuple = (-5, -30)

    # Horizontal spread for random generation
    spread: float = 200.0

    # For hover task: spawn area center (deprecated: use spawn_center)
    hover_position: Optional[List[float]] = None
    
    # For hover task: spawn area configuration
    spawn_center: Optional[List[float]] = None   # 生成区域中心 [N, E, D]
    spawn_radius: Optional[float] = None         # 生成区域半径 (m)
    
    # Deprecated: use spawn_center/spawn_radius instead
    initial_offset: Optional[List[float]] = None
    random_init_radius: Optional[float] = None

    # For trajectory tracking: total time
    trajectory_duration: Optional[float] = None
    trajectory_velocity: float = 1.5

    # ========== 地形跟踪配置 ==========
    # 启用地形跟踪模式（路径自动贴近海底）
    terrain_following: bool = False

    # 距海底距离范围 [min, max]
    clearance_range: tuple = (5.0, 12.0)

    # Y 方向最大偏移量（米）- 控制 S 形曲率
    # 0 = 直线, 20 = 轻微弯曲, 40 = 明显弯曲, 60+ = 强烈弯曲
    y_amplitude: float = 30.0

    # 随机扰动系数 (0-1)
    # 在确定性 S 形曲线基础上添加随机变化
    randomness: float = 0.3


@dataclass
class ObstacleConfig:
    """
    Configuration for obstacles (dynamic entities).
    
    海洋中的障碍物主要是动态实体（船只、鱼群、漂浮物等）。
    静态障碍物（礁石）应通过地形特征实现。
    """

    # Preset: 'none', 'sparse', 'dense', 'very_dense', 'dynamic'
    preset: str = 'none'

    # Number of obstacles (overrides preset)
    count: Optional[int] = None

    # Obstacle placement: 'random', 'on_path', 'around_goal'
    placement: str = 'random'

    # Size range
    radius_min: float = 3.0
    radius_max: float = 8.0

    # Moving obstacles - 默认启用移动障碍物
    moving: bool = True
    moving_ratio: float = 1.0  # 默认全部为移动障碍物
    max_speed: float = 1.0  # 最大速度 (m/s)
    min_speed: float = 0.3  # 最小速度 (m/s)

    # 洋流耦合（用于漂浮物）
    current_coupling: float = 0.8  # 洋流影响系数 0-1

    # Custom obstacles: list of {'position': [x,y,z], 'radius': r, 'moving': bool, 'pattern': str, ...}
    custom_obstacles: Optional[List[Dict]] = None


@dataclass 
class TaskConfig:
    """
    任务配置。
    
    包含所有任务相关的配置项：
    - path: 路径配置
    - obstacles: 障碍物配置
    - 导航参数（原 NavigationConfig，仅 path_following/terrain_following 使用）
    - 任务特定参数（如 max_cross_track_error）
    """
    
    # 路径配置（路径跟踪、轨迹跟踪任务使用）
    path: PathConfig = field(default_factory=PathConfig)
    
    # 障碍物配置
    obstacles: ObstacleConfig = field(default_factory=ObstacleConfig)
    
    # 随机种子
    seed: Optional[int] = None
    
    # ===== 导航参数（原 NavigationConfig，仅路径跟踪类任务使用）=====
    lookahead_distance: float = 3.0      # 前视距离 (m)
    cruise_speed: float = 1.5            # 巡航速度 (m/s)
    waypoint_acceptance: float = 1.0     # 航点接受半径 (m)
    
    # ===== 任务特定参数 =====
    # Path Following
    max_cross_track_error: float = 15.0  # 最大横向误差
    goal_threshold: float = 5.0  # 到达目标阈值
    
    # Hover
    hover_position: Optional[List[float]] = None  # 悬停位置 [x, y, z]
    position_tolerance: float = 2.0  # 位置容差
    
    # Docking
    docking_position: Optional[List[float]] = None  # 对接站位置
    docking_station: Optional[Dict] = None  # 对接站配置
    
    # Data Collection
    n_nodes: int = 5  # 数据采集节点数
    max_collections: int = 3  # 每节点最大采集次数
    
    # Trajectory Tracking
    trajectory_duration: float = 60.0  # 轨迹总时长
    
    # 其他任务特定参数（灵活扩展）
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        path: Union[str, PathConfig, Dict] = 'random_3d',
        obstacles: Union[str, ObstacleConfig, Dict] = 'none',
        seed: Optional[int] = None,
        **kwargs
    ) -> 'TaskConfig':
        """
        便捷构造函数。

        Args:
            path: 路径类型字符串、PathConfig 或参数字典
            obstacles: 障碍物预设字符串、ObstacleConfig 或参数字典
            seed: 随机种子
        """
        # Parse path config
        if isinstance(path, str):
            path_config = PathConfig(type=path)
        elif isinstance(path, dict):
            path_config = PathConfig(**path)
        elif isinstance(path, PathConfig):
            path_config = path
        else:
            path_config = PathConfig()

        # Parse obstacle config
        if isinstance(obstacles, str):
            obstacle_config = ObstacleConfig(preset=obstacles)
        elif isinstance(obstacles, dict):
            obstacle_config = ObstacleConfig(**obstacles)
        elif isinstance(obstacles, ObstacleConfig):
            obstacle_config = obstacles
        else:
            obstacle_config = ObstacleConfig()

        return cls(
            path=path_config,
            obstacles=obstacle_config,
            seed=seed,
        )

    @classmethod
    def for_path_following(
        cls,
        path_type: str = 'random_3d',
        n_waypoints: int = 5,
        obstacles: str = 'none',
        terrain_following: bool = False,
        **kwargs
    ) -> 'TaskConfig':
        """创建路径跟踪任务配置。"""
        return cls.create(
            path={
                'type': path_type,
                'n_waypoints': n_waypoints,
                'terrain_following': terrain_following,
                **kwargs.get('path_params', {})
            },
            obstacles=obstacles,
            **kwargs
        )

    @classmethod
    def for_hover(
        cls,
        position: List[float] = None,
        obstacles: str = 'none',
        **kwargs
    ) -> 'TaskConfig':
        """创建悬停任务配置。"""
        if position is None:
            position = [0.0, 0.0, -10.0]
        return cls.create(
            path={'type': 'hover', 'hover_position': position},
            obstacles=obstacles,
            **kwargs
        )

    @classmethod
    def for_trajectory_tracking(
        cls,
        waypoints: List[List[float]],
        duration: float,
        obstacles: str = 'none',
        **kwargs
    ) -> 'TaskConfig':
        """创建轨迹跟踪任务配置。"""
        return cls.create(
            path={
                'type': 'waypoints',
                'waypoints': waypoints,
                'trajectory_duration': duration,
            },
            obstacles=obstacles,
            **kwargs
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskConfig':
        """从字典创建。"""
        if data is None:
            data = {}
        
        # 处理 path 配置
        path_data = data.get('path', {})
        if isinstance(path_data, PathConfig):
            path = path_data
        elif isinstance(path_data, dict):
            path = PathConfig(**path_data)
        else:
            path = PathConfig()
        
        # 处理 obstacles 配置
        obstacles_data = data.get('obstacles', {})
        if isinstance(obstacles_data, ObstacleConfig):
            obstacles = obstacles_data
        elif isinstance(obstacles_data, dict):
            obstacles = ObstacleConfig(**obstacles_data)
        elif isinstance(obstacles_data, str):
            # 处理 'none' 或其他字符串 preset
            obstacles = ObstacleConfig(preset=obstacles_data)
        else:
            obstacles = ObstacleConfig()
        
        # 已知的非 extra 字段
        known_keys = {'path', 'obstacles', 'seed', 
                      'lookahead_distance', 'cruise_speed', 'waypoint_acceptance',
                      'max_cross_track_error', 
                      'goal_threshold', 'hover_position', 'position_tolerance',
                      'docking_position', 'docking_station', 'n_nodes', 
                      'max_collections', 'trajectory_duration', 'extra'}
        
        # 收集额外的未知字段
        extra = data.get('extra', {})
        for k, v in data.items():
            if k not in known_keys:
                extra[k] = v
        
        return cls(
            path=path,
            obstacles=obstacles,
            seed=data.get('seed'),
            lookahead_distance=data.get('lookahead_distance', 3.0),
            cruise_speed=data.get('cruise_speed', 1.5),
            waypoint_acceptance=data.get('waypoint_acceptance', 1.0),
            max_cross_track_error=data.get('max_cross_track_error', 15.0),
            goal_threshold=data.get('goal_threshold', 5.0),
            hover_position=data.get('hover_position'),
            position_tolerance=data.get('position_tolerance', 2.0),
            docking_position=data.get('docking_position'),
            docking_station=data.get('docking_station'),
            n_nodes=data.get('n_nodes', 5),
            max_collections=data.get('max_collections', 3),
            trajectory_duration=data.get('trajectory_duration', 60.0),
            extra=extra,
        )

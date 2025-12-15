"""
World configuration for environment generation.

WorldConfig provides a clean interface for specifying environment
parameters including path, ocean conditions, obstacles, and terrain.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class BoundsConfig:
    """
    Configuration for world bounds.

    Defines spatial boundaries for the simulation environment.
    X/Y bounds are computed from task elements + margin.
    Z bounds define the water column (surface to seafloor).
    """

    # X/Y margin (added to task element bounds)
    margin_x: float = 100.0
    margin_y: float = 100.0

    # Z direction (NED coordinate system)
    z_surface: float = 0.0        # Sea surface
    z_seafloor: float = -50.0     # Default seafloor depth
    surface_margin: float = 2.0   # Safety margin from surface
    seafloor_margin: float = 3.0  # Safety margin from seafloor

    # Computed bounds (set after initialization)
    x_min: Optional[float] = None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'BoundsConfig':
        """
        Create BoundsConfig from YAML-style nested config dict.

        Expected format:
            {'bounds': {'margin': {'x': 50, 'y': 50}, 'z': {'surface': 0, 'seafloor': -50}}}
        """
        bounds_cfg = config.get('bounds', {})
        margin = bounds_cfg.get('margin', {})
        z_cfg = bounds_cfg.get('z', {})

        return cls(
            margin_x=margin.get('x', 100.0) if isinstance(margin, dict) else 100.0,
            margin_y=margin.get('y', 100.0) if isinstance(margin, dict) else 100.0,
            z_surface=z_cfg.get('surface', 0.0) if isinstance(z_cfg, dict) else 0.0,
            z_seafloor=z_cfg.get('seafloor', -50.0) if isinstance(z_cfg, dict) else -50.0,
            surface_margin=z_cfg.get('surface_margin', 2.0) if isinstance(z_cfg, dict) else 2.0,
            seafloor_margin=z_cfg.get('seafloor_margin', 3.0) if isinstance(z_cfg, dict) else 3.0,
        )

    def compute_from_points(self, points: np.ndarray) -> 'BoundsConfig':
        """
        Compute X/Y bounds from a set of points (e.g., waypoints, positions).

        Args:
            points: Array of shape (n, 2) or (n, 3) with x, y coordinates

        Returns:
            Self with computed x_min, x_max, y_min, y_max
        """
        points = np.atleast_2d(points)
        self.x_min = float(points[:, 0].min() - self.margin_x)
        self.x_max = float(points[:, 0].max() + self.margin_x)
        self.y_min = float(points[:, 1].min() - self.margin_y)
        self.y_max = float(points[:, 1].max() + self.margin_y)
        return self

    def compute_from_center(self, center: np.ndarray) -> 'BoundsConfig':
        """
        Compute X/Y bounds centered on a single point (e.g., for Hover task).

        Args:
            center: Array of shape (2,) or (3,) with x, y coordinates

        Returns:
            Self with computed x_min, x_max, y_min, y_max
        """
        center = np.atleast_1d(center)
        self.x_min = float(center[0] - self.margin_x)
        self.x_max = float(center[0] + self.margin_x)
        self.y_min = float(center[1] - self.margin_y)
        self.y_max = float(center[1] + self.margin_y)
        return self

    def compute_from_two_points(self, p1: np.ndarray, p2: np.ndarray) -> 'BoundsConfig':
        """
        Compute X/Y bounds from two points as diagonal corners (e.g., for Docking).

        Args:
            p1: First point (e.g., AUV position)
            p2: Second point (e.g., docking position)

        Returns:
            Self with computed x_min, x_max, y_min, y_max
        """
        p1 = np.atleast_1d(p1)
        p2 = np.atleast_1d(p2)
        self.x_min = float(min(p1[0], p2[0]) - self.margin_x)
        self.x_max = float(max(p1[0], p2[0]) + self.margin_x)
        self.y_min = float(min(p1[1], p2[1]) - self.margin_y)
        self.y_max = float(max(p1[1], p2[1]) + self.margin_y)
        return self

    @property
    def x_bounds(self) -> Tuple[float, float]:
        """Get X bounds tuple."""
        if self.x_min is None or self.x_max is None:
            return (-self.margin_x, self.margin_x)
        return (self.x_min, self.x_max)

    @property
    def y_bounds(self) -> Tuple[float, float]:
        """Get Y bounds tuple."""
        if self.y_min is None or self.y_max is None:
            return (-self.margin_y, self.margin_y)
        return (self.y_min, self.y_max)

    @property
    def z_bounds(self) -> Tuple[float, float]:
        """Get Z bounds tuple (seafloor, surface)."""
        return (self.z_seafloor, self.z_surface)

    @property
    def operational_z_range(self) -> Tuple[float, float]:
        """Get safe operational Z range (with margins)."""
        z_min = self.z_seafloor + self.seafloor_margin
        z_max = self.z_surface - self.surface_margin
        return (z_min, z_max)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'x': self.x_bounds,
            'y': self.y_bounds,
            'z': self.z_bounds,
            'margin': {'x': self.margin_x, 'y': self.margin_y},
            'surface_margin': self.surface_margin,
            'seafloor_margin': self.seafloor_margin,
        }

    def __repr__(self) -> str:
        return (
            f"BoundsConfig(x={self.x_bounds}, y={self.y_bounds}, "
            f"z={self.z_bounds}, margin=({self.margin_x}, {self.margin_y}))"
        )


@dataclass
class PathConfig:
    """Configuration for path/trajectory generation."""

    # Path type: 'straight', 'curved', 'random_3d', 'custom', 'waypoints', 'terrain_following'
    type: str = 'random_3d'

    # Number of waypoints (for random generation)
    n_waypoints: int = 5

    # Custom waypoints (if type='waypoints' or 'custom')
    waypoints: Optional[List[List[float]]] = None

    # Path complexity (affects curvature for random paths)
    complexity: str = 'medium'  # 'simple', 'medium', 'complex'

    # Depth range for random generation
    depth_range: tuple = (-5, -30)

    # Horizontal spread for random generation
    spread: float = 100.0

    # For hover task: target position
    hover_position: Optional[List[float]] = None

    # For trajectory tracking: total time
    trajectory_duration: Optional[float] = None
    trajectory_velocity: float = 1.5

    # ========== 地形跟踪配置 ==========
    # 启用地形跟踪模式（路径自动贴近海底）
    terrain_following: bool = False

    # 距海底距离范围 [min, max]，类似于 depth_range 的用法
    # 例如: clearance_range: [5, 12] 表示路径在海底上方 5-12 米之间变化
    clearance_range: tuple = (5.0, 12.0)

    # 横向偏移变化系数 (0-1)，控制路径在水平方向的曲折程度
    lateral_variation: float = 0.3


@dataclass
class OceanConfig:
    """
    Configuration for ocean current conditions.
    
    This is a simplified config for WorldConfig. It supports:
    1. Simple preset selection ('calm', 'moderate', 'rough')
    2. Basic current_velocity override
    3. Pass-through of full OceanEnvironment parameters (mean_current, etc.)
    
    For advanced control, use nested parameters like:
        OceanConfig(
            preset='rough',
            mean_current={'strength': 0.75, 'tidal_enabled': True}
        )
    """

    # Preset: 'calm', 'moderate', 'rough', 'dynamic'
    preset: str = 'calm'

    # Custom current parameters (overrides preset)
    current_velocity: Optional[List[float]] = None  # [u, v, w] m/s

    # Wave parameters (for JONSWAP model)
    enable_waves: bool = False
    wave_height: float = 1.0
    wave_period: float = 8.0

    # Time-varying current
    time_varying: bool = False
    variation_period: float = 100.0
    variation_amplitude: float = 0.3
    
    # Full OceanEnvironment parameters (pass-through)
    # These allow fine-grained control of the multi-scale ocean system
    mean_current: Optional[Dict] = None  # MeanCurrentConfig parameters
    eddy_field: Optional[Dict] = None    # EddyFieldConfig parameters
    turbulence: Optional[Dict] = None    # TurbulenceConfig parameters
    seed: Optional[int] = None
    dt: Optional[float] = None
    bounds: Optional[tuple] = None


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
    # pattern: 'random_walk', 'current_drift', 'linear', 'oscillating', 'waypoint_path'
    custom_obstacles: Optional[List[Dict]] = None


@dataclass
class TerrainConfig:
    """
    Configuration for seafloor terrain.

    Supports multiple preset types and custom configurations.
    All coordinates use NED convention (negative z for depth).
    
    岩石特征（rock_features）用于替代悬浮的静态障碍物，
    更符合海洋实际情况。
    """

    # Preset: 'flat', 'slope', 'seamount', 'canyon', 'ridge', 'complex',
    #         'coastal', 'abyssal', 'rocky', None (no terrain)
    preset: str = 'flat'

    # Seafloor z-coordinate (NED: negative for underwater)
    # e.g., -50.0 means seafloor is 50m deep
    seafloor_z: float = -50.0

    # For slope terrain
    shallow_z: float = -20.0  # Shallow end z-coordinate
    deep_z: float = -80.0     # Deep end z-coordinate
    slope_direction: str = 'north'  # 'north', 'south', 'east', 'west'

    # For procedural generation
    features: Optional[List[Dict]] = None  # List of feature definitions

    # 岩石特征配置（替代静态障碍物）
    # 岩石是地形的一部分，比悬浮的静态障碍物更符合海洋实际
    rock_features: Optional[Dict] = None  # {'count': 10, 'height_range': [3, 10], 'radius_range': [5, 15]}

    # Data source for real terrain
    data_source: Optional[str] = None  # Path to GEBCO/NetCDF file
    lon_bounds: Optional[Tuple[float, float]] = None
    lat_bounds: Optional[Tuple[float, float]] = None

    # Grid resolution
    resolution: int = 100

    # Noise amplitude for natural roughness
    noise_amplitude: float = 2.0

    # Legacy compatibility (will be converted to seafloor_z)
    depth: float = 50.0

    def __post_init__(self):
        """Convert legacy depth to seafloor_z if needed."""
        # If seafloor_z wasn't explicitly set but depth was changed
        if self.seafloor_z == -50.0 and self.depth != 50.0:
            self.seafloor_z = -abs(self.depth)


@dataclass
class WorldConfig:
    """
    Complete world configuration for environment generation.

    This provides a unified interface for specifying all environmental
    parameters in a structured way.

    Example:
        world = WorldConfig(
            path=PathConfig(type='curved', n_waypoints=7),
            ocean=OceanConfig(preset='moderate'),
            obstacles=ObstacleConfig(preset='sparse'),
            terrain=TerrainConfig(preset='flat')
        )

        # Or use convenience constructor
        world = WorldConfig.create(
            path='curved',
            ocean='moderate',
            obstacles='sparse'
        )
    """

    # Sub-configurations
    path: PathConfig = field(default_factory=PathConfig)
    ocean: OceanConfig = field(default_factory=OceanConfig)
    obstacles: ObstacleConfig = field(default_factory=ObstacleConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)

    # Random seed for reproducibility
    seed: Optional[int] = None

    # Bounds for environment (auto-computed if None)
    bounds: Optional[Dict[str, tuple]] = None  # {'x': (min, max), 'y': ..., 'z': ...}

    @classmethod
    def create(
        cls,
        path: Union[str, PathConfig, Dict] = 'random_3d',
        ocean: Union[str, OceanConfig, Dict] = 'calm',
        obstacles: Union[str, ObstacleConfig, Dict] = 'none',
        terrain: Union[str, TerrainConfig, Dict] = 'flat',
        seed: Optional[int] = None,
        **kwargs
    ) -> 'WorldConfig':
        """
        Convenience constructor with flexible input types.

        Args:
            path: Path type string, PathConfig, or dict of params
            ocean: Ocean preset string, OceanConfig, or dict of params
            obstacles: Obstacle preset string, ObstacleConfig, or dict of params
            terrain: Terrain preset string, TerrainConfig, or dict of params
            seed: Random seed
            **kwargs: Additional parameters passed to sub-configs

        Returns:
            WorldConfig instance

        Example:
            # Simple string presets
            world = WorldConfig.create('curved', 'moderate', 'sparse')

            # Mixed
            world = WorldConfig.create(
                path={'type': 'waypoints', 'waypoints': [[0,0,-10], [50,0,-15]]},
                ocean='rough',
                obstacles=ObstacleConfig(count=10, moving=True)
            )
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

        # Parse ocean config
        if isinstance(ocean, str):
            ocean_config = OceanConfig(preset=ocean)
        elif isinstance(ocean, dict):
            ocean_config = OceanConfig(**ocean)
        elif isinstance(ocean, OceanConfig):
            ocean_config = ocean
        else:
            ocean_config = OceanConfig()

        # Parse obstacle config
        if isinstance(obstacles, str):
            obstacle_config = ObstacleConfig(preset=obstacles)
        elif isinstance(obstacles, dict):
            obstacle_config = ObstacleConfig(**obstacles)
        elif isinstance(obstacles, ObstacleConfig):
            obstacle_config = obstacles
        else:
            obstacle_config = ObstacleConfig()

        # Parse terrain config
        if isinstance(terrain, str):
            terrain_config = TerrainConfig(preset=terrain)
        elif isinstance(terrain, dict):
            terrain_config = TerrainConfig(**terrain)
        elif isinstance(terrain, TerrainConfig):
            terrain_config = terrain
        else:
            terrain_config = TerrainConfig()

        return cls(
            path=path_config,
            ocean=ocean_config,
            obstacles=obstacle_config,
            terrain=terrain_config,
            seed=seed
        )

    @classmethod
    def for_hover(
        cls,
        position: List[float] = None,
        ocean: str = 'calm',
        obstacles: str = 'none',
        **kwargs
    ) -> 'WorldConfig':
        """
        Create world config specifically for hover task.

        Args:
            position: Hover target position [x, y, z]
            ocean: Ocean preset
            obstacles: Obstacle preset
        """
        if position is None:
            position = [0.0, 0.0, -10.0]

        return cls.create(
            path={'type': 'hover', 'hover_position': position},
            ocean=ocean,
            obstacles=obstacles,
            **kwargs
        )

    @classmethod
    def for_trajectory(
        cls,
        waypoints: List[List[float]],
        duration: float,
        ocean: str = 'calm',
        **kwargs
    ) -> 'WorldConfig':
        """
        Create world config for trajectory tracking task.

        Args:
            waypoints: List of waypoints
            duration: Total trajectory duration in seconds
            ocean: Ocean preset
        """
        return cls.create(
            path={
                'type': 'waypoints',
                'waypoints': waypoints,
                'trajectory_duration': duration
            },
            ocean=ocean,
            **kwargs
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorldConfig':
        """Create from dictionary."""
        return cls(
            path=PathConfig(**data.get('path', {})),
            ocean=OceanConfig(**data.get('ocean', {})),
            obstacles=ObstacleConfig(**data.get('obstacles', {})),
            terrain=TerrainConfig(**data.get('terrain', {})),
            seed=data.get('seed'),
            bounds=data.get('bounds')
        )

    def generate(self, base_config: Optional[Dict[str, Any]] = None) -> 'GeneratedWorld':
        """
        Generate world objects from this configuration.

        This is a convenience method that creates a WorldGenerator
        and calls generate(), simplifying the user interface.

        Args:
            base_config: Optional base environment configuration

        Returns:
            GeneratedWorld with path, obstacles, current, terrain, initial_state

        Example:
            world_config = WorldConfig.create(
                path='curved',
                ocean='moderate',
                obstacles='sparse'
            )
            world = world_config.generate()

            # Access generated objects
            path = world.path
            obstacles = world.obstacles
            current = world.current
        """
        # Import from environment/ module
        from ..environment.world_generator import WorldGenerator, GeneratedWorld
        generator = WorldGenerator(base_config)
        return generator.generate(self)


# Preset configurations for common scenarios
WORLD_PRESETS = {
    # Training progression
    'beginner': WorldConfig.create(
        path='random_3d',
        ocean='calm',
        obstacles='none',
        terrain='flat'
    ),
    'intermediate': WorldConfig.create(
        path='random_3d',
        ocean='calm',
        obstacles='sparse',
        terrain='flat'
    ),
    'advanced': WorldConfig.create(
        path='random_3d',
        ocean='moderate',
        obstacles='dense',
        terrain='slope'
    ),
    'expert': WorldConfig.create(
        path='random_3d',
        ocean='rough',
        obstacles='dense',
        terrain='complex'
    ),

    # Specific challenges
    'hover_basic': WorldConfig.for_hover(
        position=[0, 0, -10],
        ocean='calm',
        obstacles='none'
    ),
    'hover_disturbance': WorldConfig.for_hover(
        position=[0, 0, -10],
        ocean='moderate',
        obstacles='sparse'
    ),

    # Test scenarios
    'test_straight': WorldConfig.create(
        path={'type': 'straight', 'waypoints': [[0, 0, -10], [100, 0, -10]]},
        ocean='calm',
        obstacles='none'
    ),
}


def get_world_preset(name: str) -> WorldConfig:
    """
    Get a predefined world configuration.

    Args:
        name: Preset name

    Returns:
        WorldConfig instance

    Raises:
        ValueError: If preset not found
    """
    if name not in WORLD_PRESETS:
        available = list(WORLD_PRESETS.keys())
        raise ValueError(f"Unknown world preset: {name}. Available: {available}")
    return WORLD_PRESETS[name]

"""
World configuration for environment generation.

WorldConfig 提供物理世界配置（地形、洋流、边界）。

架构说明：
- WorldConfig: 物理世界基础（terrain, ocean, bounds）
- TaskConfig: 任务相关元素（path, obstacles）— 见 task_config.py
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class BoundsConfig:
    """
    Configuration for world bounds.

    Defines spatial boundaries for the simulation environment.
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
        """Create BoundsConfig from YAML-style nested config dict."""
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
        """Compute X/Y bounds from a set of points."""
        points = np.atleast_2d(points)
        self.x_min = float(points[:, 0].min() - self.margin_x)
        self.x_max = float(points[:, 0].max() + self.margin_x)
        self.y_min = float(points[:, 1].min() - self.margin_y)
        self.y_max = float(points[:, 1].max() + self.margin_y)
        return self

    def compute_from_center(self, center: np.ndarray) -> 'BoundsConfig':
        """Compute X/Y bounds centered on a single point."""
        center = np.atleast_1d(center)
        self.x_min = float(center[0] - self.margin_x)
        self.x_max = float(center[0] + self.margin_x)
        self.y_min = float(center[1] - self.margin_y)
        self.y_max = float(center[1] + self.margin_y)
        return self

    @property
    def x_bounds(self) -> Tuple[float, float]:
        if self.x_min is None or self.x_max is None:
            return (-self.margin_x, self.margin_x)
        return (self.x_min, self.x_max)

    @property
    def y_bounds(self) -> Tuple[float, float]:
        if self.y_min is None or self.y_max is None:
            return (-self.margin_y, self.margin_y)
        return (self.y_min, self.y_max)

    @property
    def z_bounds(self) -> Tuple[float, float]:
        return (self.z_seafloor, self.z_surface)

    @property
    def operational_z_range(self) -> Tuple[float, float]:
        z_min = self.z_seafloor + self.seafloor_margin
        z_max = self.z_surface - self.surface_margin
        return (z_min, z_max)

    def to_dict(self) -> Dict[str, Any]:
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
class OceanConfig:
    """
    Configuration for ocean current conditions.
    
    Supports:
    1. Simple preset selection ('calm', 'moderate', 'rough')
    2. Basic current_velocity override
    3. Pass-through of full OceanEnvironment parameters
    """

    preset: str = 'calm'
    current_velocity: Optional[List[float]] = None  # [u, v, w] m/s

    # Wave parameters
    enable_waves: bool = False
    wave_height: float = 1.0
    wave_period: float = 8.0

    # Time-varying current
    time_varying: bool = False
    variation_period: float = 100.0
    variation_amplitude: float = 0.3
    
    # Full OceanEnvironment parameters (pass-through)
    mean_current: Optional[Dict] = None
    eddy_field: Optional[Dict] = None
    turbulence: Optional[Dict] = None
    seed: Optional[int] = None
    dt: Optional[float] = None
    bounds: Optional[tuple] = None


@dataclass
class TerrainConfig:
    """
    Configuration for seafloor terrain.

    Supports multiple preset types and custom configurations.
    All coordinates use NED convention (negative z for depth).
    """

    preset: str = 'flat'
    seafloor_z: float = -50.0

    # For slope terrain
    shallow_z: float = -20.0
    deep_z: float = -80.0
    slope_direction: str = 'north'

    # For procedural generation
    features: Optional[List[Dict]] = None

    # 岩石特征配置（替代静态障碍物）
    rock_features: Optional[Dict] = None

    # Data source for real terrain
    data_source: Optional[str] = None
    lon_bounds: Optional[Tuple[float, float]] = None
    lat_bounds: Optional[Tuple[float, float]] = None

    resolution: int = 100
    noise_amplitude: float = 2.0

    # Legacy compatibility
    depth: float = 50.0

    def __post_init__(self):
        if self.seafloor_z == -50.0 and self.depth != 50.0:
            self.seafloor_z = -abs(self.depth)


@dataclass
class WorldConfig:
    """
    物理世界配置。
    
    只包含物理世界基础元素：地形、洋流、边界。
    任务相关元素（路径、障碍物）由 TaskConfig 配置。

    Example:
        world = WorldConfig.create(
            terrain='slope',
            ocean='moderate',
        )
    """

    ocean: OceanConfig = field(default_factory=OceanConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    bounds: Optional[Dict[str, tuple]] = None  # {'x': (min, max), 'y': ..., 'z': ...}
    seed: Optional[int] = None

    @classmethod
    def create(
        cls,
        ocean: Union[str, OceanConfig, Dict] = 'calm',
        terrain: Union[str, TerrainConfig, Dict] = 'flat',
        bounds: Optional[Dict[str, tuple]] = None,
        seed: Optional[int] = None,
    ) -> 'WorldConfig':
        """
        便捷构造函数。

        Args:
            ocean: 洋流预设字符串、OceanConfig 或参数字典
            terrain: 地形预设字符串、TerrainConfig 或参数字典
            bounds: 边界配置
            seed: 随机种子
        """
        # Parse ocean config
        if isinstance(ocean, str):
            ocean_config = OceanConfig(preset=ocean)
        elif isinstance(ocean, dict):
            ocean_config = OceanConfig(**ocean)
        elif isinstance(ocean, OceanConfig):
            ocean_config = ocean
        else:
            ocean_config = OceanConfig()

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
            ocean=ocean_config,
            terrain=terrain_config,
            bounds=bounds,
            seed=seed,
        )

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorldConfig':
        return cls(
            ocean=OceanConfig(**data.get('ocean', {})),
            terrain=TerrainConfig(**data.get('terrain', {})),
            bounds=data.get('bounds'),
            seed=data.get('seed'),
        )

    def generate(self, base_config: Optional[Dict[str, Any]] = None) -> 'GeneratedWorld':
        """
        生成物理世界对象（地形、洋流）。

        Returns:
            GeneratedWorld with terrain, current, bounds
        """
        from ..environment.world_generator import WorldGenerator, GeneratedWorld
        generator = WorldGenerator(base_config)
        return generator.generate(self)


# 预设配置
WORLD_PRESETS = {
    'calm_flat': WorldConfig.create(ocean='calm', terrain='flat'),
    'calm_slope': WorldConfig.create(ocean='calm', terrain='slope'),
    'moderate_flat': WorldConfig.create(ocean='moderate', terrain='flat'),
    'moderate_slope': WorldConfig.create(ocean='moderate', terrain='slope'),
    'rough_complex': WorldConfig.create(ocean='rough', terrain='complex'),
}


def get_world_preset(name: str) -> WorldConfig:
    """获取预定义的世界配置。"""
    if name not in WORLD_PRESETS:
        available = list(WORLD_PRESETS.keys())
        raise ValueError(f"Unknown world preset: {name}. Available: {available}")
    return WORLD_PRESETS[name]

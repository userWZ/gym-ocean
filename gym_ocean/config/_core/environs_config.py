"""
Environs configuration for environment generation.

EnvironsConfig 提供海洋环境配置（地形、洋流、边界）。

架构说明：
- EnvironsConfig: 海洋环境基础（terrain, current, bounds）
- BaseTaskConfig: 任务相关元素（obstacles 等）— 见 task_config.py
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

@dataclass
class BoundsConfig:
    """
    世界边界配置。
    
    直接指定 X/Y/Z 范围，简单直观。
    Z 使用 NED 坐标系（负值表示水下深度）。
    
    YAML 配置示例:
        bounds:
          x: [-100, 100]
          y: [-50, 50]
          z: [-50, 0]      # seafloor to surface
          
    或使用默认值:
        bounds:
          x: [-100, 100]   # 只指定需要的
    """
    
    # 世界边界（直接指定范围）
    x_min: float = -100.0
    x_max: float = 100.0
    y_min: float = -50.0
    y_max: float = 50.0
    z_min: float = -50.0   # 海底（NED 坐标系）
    z_max: float = 0.0     # 海面
    
    # 安全边距（用于约束 AUV 运动范围）
    surface_margin: float = 2.0   # 距海面安全距离
    seafloor_margin: float = 3.0  # 距海底安全距离

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'BoundsConfig':
        """
        从字典创建 BoundsConfig。
        
        支持格式:
            {'x': [-100, 100], 'y': [-50, 50], 'z': [-50, 0]}
        """
        if not data:
            return cls()
        
        # 解析 x 范围
        x_min, x_max = -100.0, 100.0
        if 'x' in data:
            x_range = data['x']
            if isinstance(x_range, (list, tuple)) and len(x_range) == 2:
                x_min, x_max = x_range
        
        # 解析 y 范围
        y_min, y_max = -50.0, 50.0
        if 'y' in data:
            y_range = data['y']
            if isinstance(y_range, (list, tuple)) and len(y_range) == 2:
                y_min, y_max = y_range
        
        # 解析 z 范围
        z_min, z_max = -50.0, 0.0
        if 'z' in data:
            z_range = data['z']
            if isinstance(z_range, (list, tuple)) and len(z_range) == 2:
                z_min, z_max = z_range
        
        # 解析安全边距
        surface_margin = data.get('surface_margin', 2.0)
        seafloor_margin = data.get('seafloor_margin', 3.0)
        
        return cls(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            z_min=z_min,
            z_max=z_max,
            surface_margin=surface_margin,
            seafloor_margin=seafloor_margin,
        )

    @property
    def x_bounds(self) -> Tuple[float, float]:
        return (self.x_min, self.x_max)

    @property
    def y_bounds(self) -> Tuple[float, float]:
        return (self.y_min, self.y_max)

    @property
    def z_bounds(self) -> Tuple[float, float]:
        return (self.z_min, self.z_max)
    
    @property
    def x_range(self) -> float:
        """X 方向范围大小。"""
        return self.x_max - self.x_min
    
    @property
    def y_range(self) -> float:
        """Y 方向范围大小。"""
        return self.y_max - self.y_min
    
    @property
    def z_range(self) -> float:
        """Z 方向范围大小（水深）。"""
        return self.z_max - self.z_min
    
    @property
    def center(self) -> Tuple[float, float, float]:
        """世界中心点。"""
        return (
            (self.x_min + self.x_max) / 2,
            (self.y_min + self.y_max) / 2,
            (self.z_min + self.z_max) / 2,
        )

    @property
    def operational_z_range(self) -> Tuple[float, float]:
        """AUV 安全运动的 Z 范围。"""
        z_min = self.z_min + self.seafloor_margin
        z_max = self.z_max - self.surface_margin
        return (z_min, z_max)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'x': self.x_bounds,
            'y': self.y_bounds,
            'z': self.z_bounds,
            'surface_margin': self.surface_margin,
            'seafloor_margin': self.seafloor_margin,
        }

    def __repr__(self) -> str:
        return (
            f"BoundsConfig(x={self.x_bounds}, y={self.y_bounds}, z={self.z_bounds})"
        )


@dataclass
class CurrentConfig:
    """
    Configuration for ocean current conditions.
    
    Supports:
    1. Simple preset selection ('calm', 'moderate', 'rough')
    2. Basic current_velocity override
    3. Pass-through of full Current parameters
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
    
    # Full Current parameters (pass-through)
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
    base_depth: Optional[float] = None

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


@dataclass
class EnvironsConfig:
    """
    海洋环境配置。
    
    只包含海洋环境基础元素：地形、洋流、边界。
    任务相关元素（路径、障碍物）由 BaseTaskConfig 子类配置。

    Example:
        world = EnvironsConfig.create(
            terrain='slope',
            current='moderate',
        )
    """

    current: CurrentConfig = field(default_factory=CurrentConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    bounds: BoundsConfig = field(default_factory=BoundsConfig)
    seed: Optional[int] = None

    @classmethod
    def create(
        cls,
        current: Union[str, CurrentConfig, Dict] = 'calm',
        terrain: Union[str, TerrainConfig, Dict] = 'flat',
        bounds: Union[None, Dict, BoundsConfig] = None,
        seed: Optional[int] = None,
    ) -> 'EnvironsConfig':
        """便捷构造函数。"""
        if isinstance(current, str):
            current_config = CurrentConfig(preset=current)
        elif isinstance(current, dict):
            current_config = CurrentConfig(**current)
        elif isinstance(current, CurrentConfig):
            current_config = current
        else:
            current_config = CurrentConfig()

        if isinstance(terrain, str):
            terrain_config = TerrainConfig(preset=terrain)
        elif isinstance(terrain, dict):
            t = dict(terrain)
            if 'seafloor_z' in t and 'base_depth' not in t:
                t['base_depth'] = t.pop('seafloor_z')
            elif 'seafloor_z' in t:
                t.pop('seafloor_z')
            terrain_config = TerrainConfig(**t)
        elif isinstance(terrain, TerrainConfig):
            terrain_config = terrain
        else:
            terrain_config = TerrainConfig()

        if isinstance(bounds, BoundsConfig):
            bounds_config = bounds
        elif isinstance(bounds, dict):
            bounds_config = BoundsConfig.from_dict(bounds)
        else:
            bounds_config = BoundsConfig()

        return cls(
            current=current_config,
            terrain=terrain_config,
            bounds=bounds_config,
            seed=seed,
        )

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvironsConfig':
        if not data:
            return cls()
        return cls.create(
            current=data.get('current', data.get('ocean', 'calm')),
            terrain=data.get('terrain', 'flat'),
            bounds=data.get('bounds'),
            seed=data.get('seed'),
        )



# 预设配置
ENVIRONS_PRESETS = {
    'calm_flat': EnvironsConfig.create(current='calm', terrain='flat'),
    'calm_slope': EnvironsConfig.create(current='calm', terrain='slope'),
    'moderate_flat': EnvironsConfig.create(current='moderate', terrain='flat'),
    'moderate_slope': EnvironsConfig.create(current='moderate', terrain='slope'),
    'rough_complex': EnvironsConfig.create(current='rough', terrain='complex'),
}


def get_environs_preset(name: str) -> EnvironsConfig:
    """获取预定义的海洋环境配置。"""
    if name not in ENVIRONS_PRESETS:
        available = list(ENVIRONS_PRESETS.keys())
        raise ValueError(f"Unknown world preset: {name}. Available: {available}")
    return ENVIRONS_PRESETS[name]

"""
地形预设生成器 - 基于配置创建地形对象

使用注册表模式处理不同地形预设，从 WorldGenerator 中分离地形生成逻辑。

用法:
    from gym_ocean.environment.terrain import TerrainPresetGenerator
    from gym_ocean.config import TerrainConfig, BoundsConfig
    
    generator = TerrainPresetGenerator()
    terrain = generator.generate(terrain_config, bounds)
"""

from typing import Any, Dict, Optional, Callable
import numpy as np

from ...config import TerrainConfig, BoundsConfig


class TerrainPresetGenerator:
    """
    地形预设生成器。
    
    基于配置中的预设类型生成对应的地形对象。
    使用注册表模式实现不同预设的处理。
    """
    
    # 预设处理器注册表
    PRESET_HANDLERS: Dict[str, str] = {
        'flat': '_generate_flat',
        'slope': '_generate_slope',
        'seamount': '_generate_seamount',
        'canyon': '_generate_canyon',
        'ridge': '_generate_ridge',
        'coastal': '_generate_coastal',
        'abyssal': '_generate_abyssal',
        'hills': '_generate_complex',
        'complex': '_generate_complex',
        'rocky': '_generate_rocky',
        'custom': '_generate_custom',
    }
    
    def generate(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Optional[Any]:
        """
        根据配置生成地形。
        
        Args:
            config: 地形配置
            bounds: 边界配置
            
        Returns:
            Terrain 对象，如果预设为 None 则返回 None
        """
        if config.preset is None:
            return None
            
        preset = config.preset.lower()
        
        # 处理数据源加载
        if config.data_source is not None:
            return self._generate_from_data(config, bounds)
        
        # 获取处理器
        handler_name = self.PRESET_HANDLERS.get(preset, '_generate_default')
        handler = getattr(self, handler_name)
        
        terrain = handler(config, bounds)
        
        # 如果配置了岩石特征且不是 rocky 预设，添加岩石
        if config.rock_features is not None and preset != 'rocky':
            terrain = self._add_rock_features(terrain, config.rock_features)
            
        return terrain
    
    def _get_common_params(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Dict[str, Any]:
        """获取通用生成参数。"""
        seafloor_z = config.seafloor_z if config.seafloor_z != -50.0 else bounds.z_seafloor
        return {
            'x_bounds': bounds.x_bounds,
            'y_bounds': bounds.y_bounds,
            'resolution': config.resolution,
            'seafloor_z': seafloor_z,
        }
    
    def _generate_from_data(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """从数据文件加载地形。"""
        from .seafloor import Terrain
        
        if config.lon_bounds is not None and config.lat_bounds is not None:
            return Terrain.from_gebco(
                filepath=config.data_source,
                lon_bounds=config.lon_bounds,
                lat_bounds=config.lat_bounds,
                resolution=config.resolution
            )
        else:
            return Terrain.from_file(
                config.data_source, 
                bounds.x_bounds, 
                bounds.y_bounds
            )
    
    def _generate_flat(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成平坦地形。"""
        from .seafloor import Terrain
        params = self._get_common_params(config, bounds)
        
        return Terrain.generate_flat(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            seafloor_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_slope(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成斜坡地形。"""
        from .seafloor import Terrain
        params = self._get_common_params(config, bounds)
        
        return Terrain.generate_slope(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            shallow_z=config.shallow_z,
            deep_z=config.deep_z,
            direction=config.slope_direction,
            resolution=params['resolution']
        )
    
    def _generate_seamount(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成海山地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.seamount_chain(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            base_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_canyon(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成峡谷地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.submarine_canyon(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            base_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_ridge(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成海脊地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.mid_ocean_ridge(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            base_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_coastal(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成海岸地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.coastal_waters(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            shore_z=config.shallow_z,
            offshore_z=config.deep_z,
            resolution=params['resolution']
        )
    
    def _generate_abyssal(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成深海平原地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.abyssal_plain(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            seafloor_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_complex(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成复杂/丘陵地形。"""
        from .presets import TerrainPresets
        params = self._get_common_params(config, bounds)
        
        return TerrainPresets.complex(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            base_z=params['seafloor_z'],
            resolution=params['resolution']
        )
    
    def _generate_rocky(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成岩石地形（平坦基础 + 岩石特征）。"""
        from .seafloor import Terrain
        from .generator import TerrainGenerator
        
        params = self._get_common_params(config, bounds)
        
        # 创建平坦基础
        terrain = Terrain.generate_flat(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            seafloor_z=params['seafloor_z'],
            resolution=params['resolution']
        )
        
        # 添加岩石特征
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
        
        return terrain
    
    def _generate_custom(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """生成自定义特征地形。"""
        from .seafloor import Terrain
        params = self._get_common_params(config, bounds)
        
        if config.features is None:
            return self._generate_default(config, bounds)
            
        return Terrain.generate_with_features(
            x_bounds=params['x_bounds'],
            y_bounds=params['y_bounds'],
            base_z=params['seafloor_z'],
            features=config.features,
            resolution=params['resolution'],
            noise_amplitude=config.noise_amplitude
        )
    
    def _generate_default(
        self, 
        config: TerrainConfig, 
        bounds: BoundsConfig
    ) -> Any:
        """默认地形生成器（回退到平坦地形）。"""
        return self._generate_flat(config, bounds)
    
    def _add_rock_features(
        self, 
        terrain: Any, 
        rock_cfg: Dict[str, Any]
    ) -> Any:
        """为地形添加岩石特征。"""
        from .generator import TerrainGenerator
        
        return (
            TerrainGenerator(terrain)
            .add_rocks(
                n_rocks=rock_cfg.get('count', 10),
                height_range=tuple(rock_cfg.get('height_range', [3.0, 10.0])),
                radius_range=tuple(rock_cfg.get('radius_range', [5.0, 12.0])),
            )
            .build()
        )

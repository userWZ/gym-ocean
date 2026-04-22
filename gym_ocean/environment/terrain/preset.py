"""
Terrain presets and factory.

Provides:
- TerrainPreset: Pre-configured terrain recipes + factory from global config
  - Static methods for common terrain configurations (flat, seamount_chain, etc.)
  - from_config() factory for creating Terrain from TerrainConfig + BoundsConfig
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from .terrain import Terrain
from .generator import TerrainGenerator

from ...config import TerrainConfig, BoundsConfig


class TerrainPreset:
    """
    Terrain presets and factory.

    Combines preset recipes (static methods) with a config-based factory.
    All presets create Terrain objects with NED coordinates.
    """

    # === Preset registry for from_config dispatch ===
    PRESET_HANDLERS: Dict[str, str] = {
        "flat": "_create_flat",
        "slope": "_create_slope",
        "seamount": "_create_seamount",
        "canyon": "_create_canyon",
        "ridge": "_create_ridge",
        "coastal": "_create_coastal",
        "abyssal": "_create_abyssal",
        "hills": "_create_complex",
        "complex": "_create_complex",
        "rocky": "_create_rocky",
        "custom": "_create_custom",
    }

    # =========================================================================
    # Factory: global config -> Terrain instance
    # =========================================================================

    @classmethod
    def from_config(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[Terrain]:
        """
        Create Terrain from global TerrainConfig + BoundsConfig.

        Used by EnvironsGenerator. Dispatches to internal handlers
        based on config.preset.

        Args:
            config: Terrain configuration
            bounds: Bounds configuration

        Returns:
            Terrain object, or None if preset is None
        """
        if config.preset is None:
            return None

        preset = config.preset.lower()

        if config.data_source is not None:
            return cls._load_from_data(config, bounds)

        handler_name = cls.PRESET_HANDLERS.get(preset, "_create_flat")
        handler = getattr(cls, handler_name)

        terrain = handler(config, bounds, rng=rng)

        if config.rock_features is not None and preset != "rocky":
            terrain = cls._add_rock_features(terrain, config.rock_features, rng=rng)

        return terrain

    # =========================================================================
    # Preset recipes (standalone terrain construction)
    # =========================================================================

    @staticmethod
    def flat(
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        seafloor_z: float = -50.0,
        resolution: int = 50,
    ) -> Terrain:
        """Flat seafloor."""
        return Terrain.generate_flat(x_bounds, y_bounds, seafloor_z, resolution)

    @staticmethod
    def abyssal_plain(
        x_bounds: Tuple[float, float] = (-200, 200),
        y_bounds: Tuple[float, float] = (-200, 200),
        seafloor_z: float = -100.0,
        resolution: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Deep abyssal plain with minor variations."""
        terrain = Terrain.generate_flat(x_bounds, y_bounds, seafloor_z, resolution)

        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_fractal(scale=5, octaves=3, persistence=0.4)
            .add_noise(amplitude=2, smoothness=3)
            .build()
        )

    @staticmethod
    def continental_slope(
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        shallow_z: float = -20.0,
        deep_z: float = -100.0,
        resolution: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Continental slope terrain."""
        terrain = Terrain.generate_flat(x_bounds, y_bounds, shallow_z, resolution)

        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_continental_shelf(
                position=0,
                transition_width=40,
                shallow_z=shallow_z,
                deep_z=deep_z,
                direction="north",
            )
            .add_noise(amplitude=3, smoothness=2)
            .build()
        )

    @staticmethod
    def seamount_chain(
        x_bounds: Tuple[float, float] = (-150, 150),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -80.0,
        resolution: int = 150,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Chain of volcanic seamounts."""
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        generator = TerrainGenerator.from_terrain(terrain, rng=rng)

        seamounts = [
            ((-100, 0), 30, 40, "gaussian"),
            ((-50, 20), 25, 35, "cone"),
            ((0, -10), 40, 50, "plateau"),
            ((50, 15), 28, 38, "gaussian"),
            ((100, -5), 22, 30, "cone"),
        ]

        for center, height, radius, shape in seamounts:
            generator.add_seamount(center=center, height=height, radius=radius, shape=shape)

        return (
            generator.add_fractal(scale=8, octaves=3).add_noise(amplitude=2, smoothness=2).build()
        )

    @staticmethod
    def submarine_canyon(
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -60.0,
        resolution: int = 150,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Seafloor with submarine canyon system."""
        terrain = Terrain.generate_slope(
            x_bounds,
            y_bounds,
            shallow_z=-40.0,
            deep_z=-80.0,
            direction="north",
            resolution=resolution,
        )

        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_canyon(start=(-80, -50), end=(80, 50), depth=25, width=30)
            .add_canyon(start=(-40, -80), end=(0, 0), depth=15, width=20)
            .add_canyon(start=(40, 80), end=(0, 0), depth=15, width=20)
            .add_noise(amplitude=3, smoothness=2)
            .build()
        )

    @staticmethod
    def mid_ocean_ridge(
        x_bounds: Tuple[float, float] = (-150, 150),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -100.0,
        resolution: int = 150,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Mid-ocean ridge with rift valley."""
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        generator = TerrainGenerator.from_terrain(terrain, rng=rng)

        generator.add_ridge(start=(-140, 0), end=(140, 0), height=35, width=60)
        generator.add_canyon(start=(-140, 0), end=(140, 0), depth=10, width=15)

        for y in [-60, -30, 30, 60]:
            generator.add_canyon(start=(-20, y), end=(20, y), depth=12, width=12)

        generator.add_seamount(center=(0, 0), height=20, radius=25, shape="cone")
        generator.add_seamount(center=(60, 15), height=15, radius=20, shape="cone")
        generator.add_seamount(center=(-60, -15), height=15, radius=20, shape="cone")

        return (
            generator.add_fractal(scale=10, octaves=3).add_noise(amplitude=3, smoothness=2).build()
        )

    @staticmethod
    def coastal_waters(
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        shore_z: float = -5.0,
        offshore_z: float = -40.0,
        resolution: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Coastal waters with gentle slope."""
        terrain = Terrain.generate_slope(
            x_bounds,
            y_bounds,
            shallow_z=shore_z,
            deep_z=offshore_z,
            direction="north",
            resolution=resolution,
        )

        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_noise(amplitude=1.5, smoothness=2)
            .build()
        )

    @staticmethod
    def complex(
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -50.0,
        resolution: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """Complex terrain with mixed features."""
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_seamount(center=(-50, 50), height=20, radius=30, shape="gaussian")
            .add_seamount(center=(50, -50), height=15, radius=25, shape="plateau")
            .add_canyon(start=(-80, -80), end=(80, 80), depth=15, width=25)
            .add_ridge(start=(-80, 80), end=(80, -80), height=12, width=20)
            .add_fractal(scale=8, octaves=4)
            .add_noise(amplitude=2, smoothness=1.5)
            .build()
        )

    hills = complex

    # =========================================================================
    # Internal factory handlers (called by from_config)
    # =========================================================================

    @classmethod
    def _get_common_params(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
    ) -> Dict[str, Any]:
        """获取通用生成参数。"""
        base_depth = config.base_depth if config.base_depth is not None else bounds.z_min
        return {
            "x_bounds": bounds.x_bounds,
            "y_bounds": bounds.y_bounds,
            "resolution": config.resolution,
            "base_depth": base_depth,
        }

    @classmethod
    def _load_from_data(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
    ) -> Terrain:
        """从数据文件加载地形。"""
        if config.lon_bounds is not None and config.lat_bounds is not None:
            return Terrain.from_gebco(
                filepath=config.data_source,
                lon_bounds=config.lon_bounds,
                lat_bounds=config.lat_bounds,
                resolution=config.resolution,
            )
        else:
            return Terrain.from_file(config.data_source, bounds.x_bounds, bounds.y_bounds)

    @classmethod
    def _create_flat(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成平坦地形。"""
        params = cls._get_common_params(config, bounds)
        return Terrain.generate_flat(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            seafloor_z=params["base_depth"],
            resolution=params["resolution"],
        )

    @classmethod
    def _create_slope(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成斜坡地形。"""
        params = cls._get_common_params(config, bounds)
        return Terrain.generate_slope(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            shallow_z=config.shallow_z,
            deep_z=config.deep_z,
            direction=config.slope_direction,
            resolution=params["resolution"],
        )

    @classmethod
    def _create_seamount(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成海山地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.seamount_chain(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            base_z=params["base_depth"],
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_canyon(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成峡谷地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.submarine_canyon(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            base_z=params["base_depth"],
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_ridge(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成海脊地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.mid_ocean_ridge(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            base_z=params["base_depth"],
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_coastal(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成海岸地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.coastal_waters(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            shore_z=config.shallow_z,
            offshore_z=config.deep_z,
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_abyssal(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成深海平原地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.abyssal_plain(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            seafloor_z=params["base_depth"],
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_complex(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成复杂/丘陵地形。"""
        params = cls._get_common_params(config, bounds)
        return cls.complex(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            base_z=params["base_depth"],
            resolution=params["resolution"],
            rng=rng,
        )

    @classmethod
    def _create_rocky(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成岩石地形（平坦基础 + 岩石特征）。"""
        params = cls._get_common_params(config, bounds)

        terrain = Terrain.generate_flat(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            seafloor_z=params["base_depth"],
            resolution=params["resolution"],
        )

        rock_cfg = config.rock_features or {}
        terrain = (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_rocks(
                n_rocks=rock_cfg.get("count", 15),
                height_range=tuple(rock_cfg.get("height_range", [3.0, 12.0])),
                radius_range=tuple(rock_cfg.get("radius_range", [5.0, 15.0])),
            )
            .add_noise(amplitude=config.noise_amplitude)
            .build()
        )

        return terrain

    @classmethod
    def _create_custom(
        cls,
        config: TerrainConfig,
        bounds: BoundsConfig,
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """生成自定义特征地形。"""
        params = cls._get_common_params(config, bounds)

        if config.features is None:
            return cls._create_flat(config, bounds)

        return TerrainGenerator.from_features(
            x_bounds=params["x_bounds"],
            y_bounds=params["y_bounds"],
            base_z=params["base_depth"],
            features=config.features,
            resolution=params["resolution"],
            noise_amplitude=config.noise_amplitude,
            rng=rng,
        )

    @classmethod
    def _add_rock_features(
        cls,
        terrain: Terrain,
        rock_cfg: Dict[str, Any],
        rng: Optional[np.random.Generator] = None,
    ) -> Terrain:
        """为地形添加岩石特征。"""
        return (
            TerrainGenerator.from_terrain(terrain, rng=rng)
            .add_rocks(
                n_rocks=rock_cfg.get("count", 10),
                height_range=tuple(rock_cfg.get("height_range", [3.0, 10.0])),
                radius_range=tuple(rock_cfg.get("radius_range", [5.0, 12.0])),
            )
            .build()
        )

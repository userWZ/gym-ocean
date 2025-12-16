"""
Terrain Presets for common seafloor configurations.

Provides ready-to-use terrain configurations for various scenarios.
All presets use NED coordinates (negative z for depth).

Usage:
    from gym_ocean.environment.terrain import TerrainPresets

    # Get a preset terrain
    terrain = TerrainPresets.seamount_chain()
    terrain = TerrainPresets.submarine_canyon()
"""

from typing import Tuple, Optional

from .seafloor import Terrain
from .generator import TerrainGenerator


class TerrainPresets:
    """
    Pre-configured terrain presets for common scenarios.

    All presets create Terrain objects with NED coordinates.
    """

    @staticmethod
    def flat(
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        seafloor_z: float = -50.0,
        resolution: int = 50
    ) -> Terrain:
        """
        Flat seafloor.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            seafloor_z: Seafloor z-coordinate (negative)
            resolution: Grid resolution

        Returns:
            Flat terrain
        """
        return Terrain.generate_flat(x_bounds, y_bounds, seafloor_z, resolution)

    @staticmethod
    def abyssal_plain(
        x_bounds: Tuple[float, float] = (-200, 200),
        y_bounds: Tuple[float, float] = (-200, 200),
        seafloor_z: float = -100.0,
        resolution: int = 100
    ) -> Terrain:
        """
        Deep abyssal plain with minor variations.

        Simulates deep ocean floor with gentle undulations.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            seafloor_z: Base seafloor z-coordinate
            resolution: Grid resolution

        Returns:
            Abyssal plain terrain
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, seafloor_z, resolution)

        return (
            TerrainGenerator(terrain)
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
        resolution: int = 100
    ) -> Terrain:
        """
        Continental slope terrain.

        Simulates transition from shallow continental shelf to deep ocean.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            shallow_z: Shallow end z-coordinate
            deep_z: Deep end z-coordinate
            resolution: Grid resolution

        Returns:
            Continental slope terrain
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, shallow_z, resolution)

        return (
            TerrainGenerator(terrain)
            .add_continental_shelf(
                position=0,
                transition_width=40,
                shallow_z=shallow_z,
                deep_z=deep_z,
                direction='north'
            )
            .add_noise(amplitude=3, smoothness=2)
            .build()
        )

    @staticmethod
    def seamount_chain(
        x_bounds: Tuple[float, float] = (-150, 150),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -80.0,
        resolution: int = 150
    ) -> Terrain:
        """
        Chain of volcanic seamounts.

        Creates a series of underwater mountains along a line.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate
            resolution: Grid resolution

        Returns:
            Seamount chain terrain
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        generator = TerrainGenerator(terrain)

        # Add multiple seamounts along a chain
        seamounts = [
            ((-100, 0), 30, 40, 'gaussian'),
            ((-50, 20), 25, 35, 'cone'),
            ((0, -10), 40, 50, 'plateau'),
            ((50, 15), 28, 38, 'gaussian'),
            ((100, -5), 22, 30, 'cone'),
        ]

        for center, height, radius, shape in seamounts:
            generator.add_seamount(
                center=center,
                height=height,
                radius=radius,
                shape=shape
            )

        return (
            generator
            .add_fractal(scale=8, octaves=3)
            .add_noise(amplitude=2, smoothness=2)
            .build()
        )

    @staticmethod
    def submarine_canyon(
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -60.0,
        resolution: int = 150
    ) -> Terrain:
        """
        Seafloor with submarine canyon system.

        Creates a main canyon with tributary canyons.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate
            resolution: Grid resolution

        Returns:
            Canyon terrain
        """
        terrain = Terrain.generate_slope(
            x_bounds, y_bounds,
            shallow_z=-40.0,
            deep_z=-80.0,
            direction='north',
            resolution=resolution
        )

        return (
            TerrainGenerator(terrain)
            # Main canyon
            .add_canyon(
                start=(-80, -50),
                end=(80, 50),
                depth=25,
                width=30
            )
            # Tributary canyons
            .add_canyon(
                start=(-40, -80),
                end=(0, 0),
                depth=15,
                width=20
            )
            .add_canyon(
                start=(40, 80),
                end=(0, 0),
                depth=15,
                width=20
            )
            .add_noise(amplitude=3, smoothness=2)
            .build()
        )

    @staticmethod
    def mid_ocean_ridge(
        x_bounds: Tuple[float, float] = (-150, 150),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -100.0,
        resolution: int = 150
    ) -> Terrain:
        """
        Mid-ocean ridge with rift valley.

        Creates an oceanic spreading center with central rift.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate
            resolution: Grid resolution

        Returns:
            Mid-ocean ridge terrain
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        generator = TerrainGenerator(terrain)

        # Main ridge
        generator.add_ridge(
            start=(-140, 0),
            end=(140, 0),
            height=35,
            width=60
        )

        # Rift valley along ridge crest
        generator.add_canyon(
            start=(-140, 0),
            end=(140, 0),
            depth=10,
            width=15
        )

        # Transform faults (offset canyons)
        for y in [-60, -30, 30, 60]:
            generator.add_canyon(
                start=(-20, y),
                end=(20, y),
                depth=12,
                width=12
            )

        # Volcanic features
        generator.add_seamount(center=(0, 0), height=20, radius=25, shape='cone')
        generator.add_seamount(center=(60, 15), height=15, radius=20, shape='cone')
        generator.add_seamount(center=(-60, -15), height=15, radius=20, shape='cone')

        return (
            generator
            .add_fractal(scale=10, octaves=3)
            .add_noise(amplitude=3, smoothness=2)
            .build()
        )

    @staticmethod
    def coastal_waters(
        x_bounds: Tuple[float, float] = (-50, 150),
        y_bounds: Tuple[float, float] = (-50, 50),
        shore_z: float = -5.0,
        offshore_z: float = -40.0,
        resolution: int = 100
    ) -> Terrain:
        """
        Coastal waters with gentle slope.

        Simulates nearshore environment with gradual depth increase.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            shore_z: Depth near shore
            offshore_z: Depth at offshore end
            resolution: Grid resolution

        Returns:
            Coastal terrain
        """
        terrain = Terrain.generate_slope(
            x_bounds, y_bounds,
            shallow_z=shore_z,
            deep_z=offshore_z,
            direction='north',
            resolution=resolution
        )

        return (
            TerrainGenerator(terrain)
            .add_noise(amplitude=1.5, smoothness=2)
            .build()
        )

    @staticmethod
    def complex(
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -50.0,
        resolution: int = 100
    ) -> Terrain:
        """
        Complex terrain with mixed features.

        Creates varied terrain for challenging navigation.

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate
            resolution: Grid resolution

        Returns:
            Complex terrain
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        return (
            TerrainGenerator(terrain)
            # Seamounts
            .add_seamount(center=(-50, 50), height=20, radius=30, shape='gaussian')
            .add_seamount(center=(50, -50), height=15, radius=25, shape='plateau')
            # Canyon
            .add_canyon(
                start=(-80, -80),
                end=(80, 80),
                depth=15,
                width=25
            )
            # Ridge
            .add_ridge(
                start=(-80, 80),
                end=(80, -80),
                height=12,
                width=20
            )
            # Natural variation
            .add_fractal(scale=8, octaves=4)
            .add_noise(amplitude=2, smoothness=1.5)
            .build()
        )

    # Aliases for backward compatibility with EnvironsConfig presets
    hills = complex

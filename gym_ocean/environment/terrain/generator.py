"""
Terrain Generator for procedural seafloor feature generation.

This module provides a builder-pattern interface for adding geological
features to terrain. All features use NED coordinates (negative z for depth).

Usage:
    from gym_ocean.environment.terrain import Terrain, TerrainGenerator

    # Create base terrain
    terrain = Terrain.generate_flat(seafloor_z=-50.0)

    # Add features using builder pattern
    terrain = (
        TerrainGenerator.from_terrain(terrain)
        .add_seamount(center=(50, 0), height=20, radius=30)
        .add_canyon(start=(0, -50), end=(100, -50), depth=15, width=20)
        .add_noise(amplitude=2)
        .build()
    )

    # Or from feature list (replaces Terrain.generate_with_features)
    terrain = TerrainGenerator.from_features(
        x_bounds=(-100, 100), y_bounds=(-100, 100), base_z=-50.0,
        features=[
            {'type': 'seamount', 'center': (50, 0), 'height': 20, 'radius': 30},
        ]
    )
"""

from typing import Tuple, Optional, List, Dict, Any

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal
import numpy as np
from .terrain import Terrain

Position2D = Tuple[float, float]


class TerrainGenerator:
    """
    Builder-pattern terrain feature generator.

    Provides methods to add geological features to existing terrain:
    - Seamounts (volcanic mountains)
    - Canyons (submarine canyons)
    - Ridges (mid-ocean ridges)
    - Continental shelves
    - Noise and roughness

    All modifications use NED coordinates where:
    - Height is ADDED to seafloor z (making it less negative/shallower)
    - Depth is SUBTRACTED from seafloor z (making it more negative/deeper)

    Example:
        terrain = (
            TerrainGenerator.from_terrain(base_terrain)
            .add_seamount(center=(50, 50), height=20, radius=30)
            .add_canyon(start=(0, 50), end=(100, 50), depth=15, width=20)
            .add_noise(amplitude=2, smoothness=1)
            .build()
        )
    """

    def __init__(
        self,
        terrain_data: np.ndarray,
        x_bounds: Tuple[float, float],
        y_bounds: Tuple[float, float],
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize generator with raw terrain data.

        Args:
            terrain_data: 2D numpy array of z-values
            x_bounds: (x_min, x_max) spatial bounds
            y_bounds: (y_min, y_max) spatial bounds
        """
        self._modified_data = terrain_data.copy()
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds
        self._rng = rng if rng is not None else np.random.default_rng()

        self._x = np.linspace(x_bounds[0], x_bounds[1], terrain_data.shape[0])
        self._y = np.linspace(y_bounds[0], y_bounds[1], terrain_data.shape[1])
        self._X, self._Y = np.meshgrid(self._x, self._y, indexing="ij")

    @classmethod
    def from_terrain(
        cls,
        terrain: "Terrain",
        rng: Optional[np.random.Generator] = None,
    ) -> "TerrainGenerator":
        """
        Create generator from a Terrain object.

        Args:
            terrain: Terrain object to modify

        Returns:
            TerrainGenerator initialized with the terrain's data
        """
        return cls(
            terrain.terrain_data,
            (terrain.x_min, terrain.x_max),
            (terrain.y_min, terrain.y_max),
            rng=rng,
        )

    @classmethod
    def from_features(
        cls,
        x_bounds: Tuple[float, float] = (-100, 100),
        y_bounds: Tuple[float, float] = (-100, 100),
        base_z: float = -50.0,
        features: Optional[List[Dict[str, Any]]] = None,
        resolution: int = 100,
        noise_amplitude: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> "Terrain":
        """
        Generate terrain with geological features.

        Convenience classmethod that replaces Terrain.generate_with_features().

        Args:
            x_bounds: X spatial bounds
            y_bounds: Y spatial bounds
            base_z: Base seafloor z-coordinate (negative)
            features: List of feature definitions. Each dict can have:
                - type: 'seamount', 'canyon', 'ridge', 'shelf'
                - center/start/end: Position parameters
                - height/depth: Feature height or depth
                - radius/width: Feature extent
                - shape: 'gaussian', 'cone', 'plateau' (for seamounts)
            resolution: Grid resolution
            noise_amplitude: Random noise to add (meters)

        Returns:
            Terrain with specified features
        """
        terrain = Terrain.generate_flat(x_bounds, y_bounds, base_z, resolution)

        if features:
            generator = cls.from_terrain(terrain, rng=rng)

            for feature in features:
                ftype = feature.get("type", "").lower()

                if ftype == "seamount":
                    generator.add_seamount(
                        center=feature.get("center", (0, 0)),
                        height=feature.get("height", 20),
                        radius=feature.get("radius", 30),
                        shape=feature.get("shape", "gaussian"),
                    )
                elif ftype == "canyon":
                    generator.add_canyon(
                        start=feature.get("start", (0, 0)),
                        end=feature.get("end", (100, 0)),
                        depth=feature.get("depth", 20),
                        width=feature.get("width", 20),
                    )
                elif ftype == "ridge":
                    generator.add_ridge(
                        start=feature.get("start", (0, 0)),
                        end=feature.get("end", (100, 0)),
                        height=feature.get("height", 15),
                        width=feature.get("width", 30),
                    )
                elif ftype == "shelf":
                    generator.add_continental_shelf(
                        position=feature.get("position", 0),
                        transition_width=feature.get("width", 30),
                        shallow_z=feature.get("shallow_z", -20),
                        deep_z=feature.get("deep_z", -80),
                    )

            if noise_amplitude > 0:
                generator.add_noise(amplitude=noise_amplitude)

            terrain = generator.build()

        return terrain

    def add_seamount(
        self,
        center: Position2D,
        height: float,
        radius: float,
        shape: Literal["gaussian", "cone", "plateau"] = "gaussian",
    ) -> "TerrainGenerator":
        """
        Add a seamount (underwater volcanic mountain).

        Args:
            center: (x, y) position of seamount peak
            height: Height of seamount in meters (positive value).
                   Seafloor will rise by this amount (z becomes less negative).
            radius: Base radius in meters
            shape: Shape profile
                - 'gaussian': Smooth bell-shaped (most realistic)
                - 'cone': Linear conical shape
                - 'plateau': Flat-topped (guyot/tablemount)

        Returns:
            Self for method chaining
        """
        cx, cy = center
        dist = np.sqrt((self._X - cx) ** 2 + (self._Y - cy) ** 2)

        if shape == "gaussian":
            sigma = radius / 3.0
            feature = height * np.exp(-(dist**2) / (2 * sigma**2))

        elif shape == "cone":
            feature = np.where(dist < radius, height * (1 - dist / radius), 0)

        elif shape == "plateau":
            flat_radius = radius * 0.6
            feature = np.where(
                dist < flat_radius,
                height,
                np.where(
                    dist < radius, height * (1 - (dist - flat_radius) / (radius - flat_radius)), 0
                ),
            )
        else:
            feature = np.zeros_like(self._X)

        self._modified_data += feature

        return self

    def add_canyon(
        self, start: Position2D, end: Position2D, depth: float, width: float
    ) -> "TerrainGenerator":
        """
        Add a submarine canyon.

        Args:
            start: (x, y) starting point
            end: (x, y) ending point
            depth: Canyon depth in meters (positive value).
                  Seafloor will drop by this amount (z becomes more negative).
            width: Canyon width in meters

        Returns:
            Self for method chaining
        """
        x0, y0 = start
        x1, y1 = end

        dx = x1 - x0
        dy = y1 - y0
        length = np.sqrt(dx**2 + dy**2) + 1e-10

        ux, uy = dx / length, dy / length

        t = ((self._X - x0) * dx + (self._Y - y0) * dy) / (length**2)
        t = np.clip(t, 0, 1)

        closest_x = x0 + t * dx
        closest_y = y0 + t * dy

        dist_to_line = np.sqrt((self._X - closest_x) ** 2 + (self._Y - closest_y) ** 2)

        half_width = width / 2
        canyon_depth = np.where(
            dist_to_line < half_width, depth * (1 - dist_to_line / half_width), 0
        )

        taper = np.sin(t * np.pi)
        canyon_depth *= taper

        self._modified_data -= canyon_depth

        return self

    def add_ridge(
        self, start: Position2D, end: Position2D, height: float, width: float
    ) -> "TerrainGenerator":
        """
        Add an ocean ridge.

        Args:
            start: (x, y) starting point
            end: (x, y) ending point
            height: Ridge height in meters (positive value).
                   Seafloor will rise by this amount.
            width: Ridge width in meters

        Returns:
            Self for method chaining
        """
        x0, y0 = start
        x1, y1 = end

        dx = x1 - x0
        dy = y1 - y0
        length = np.sqrt(dx**2 + dy**2) + 1e-10

        t = ((self._X - x0) * dx + (self._Y - y0) * dy) / (length**2)
        t = np.clip(t, 0, 1)

        closest_x = x0 + t * dx
        closest_y = y0 + t * dy

        dist_to_line = np.sqrt((self._X - closest_x) ** 2 + (self._Y - closest_y) ** 2)

        sigma = width / 4
        ridge_height = height * np.exp(-(dist_to_line**2) / (2 * sigma**2))

        taper = np.sin(t * np.pi)
        ridge_height *= taper

        self._modified_data += ridge_height

        return self

    def add_continental_shelf(
        self,
        position: float,
        transition_width: float = 30.0,
        shallow_z: float = -20.0,
        deep_z: float = -80.0,
        direction: Literal["north", "south", "east", "west"] = "north",
    ) -> "TerrainGenerator":
        """
        Add a continental shelf transition.

        Creates a smooth transition from shallow water to deep water.

        Args:
            position: Position of shelf edge along the direction axis (meters)
            transition_width: Width of the transition zone (meters)
            shallow_z: Seafloor z on shallow side (negative, closer to 0)
            deep_z: Seafloor z on deep side (negative, more negative)
            direction: Direction of depth increase

        Returns:
            Self for method chaining
        """
        if direction in ["north", "south"]:
            coord = self._X
        else:
            coord = self._Y

        if direction in ["south", "west"]:
            coord = -coord
            position = -position

        steepness = 4 / transition_width
        t = 1 / (1 + np.exp(-steepness * (coord - position)))

        shelf_z = shallow_z + (deep_z - shallow_z) * t

        self._modified_data = shelf_z

        return self

    def add_noise(self, amplitude: float = 2.0, smoothness: float = 1.0) -> "TerrainGenerator":
        """
        Add random noise for natural roughness.

        Args:
            amplitude: Noise amplitude in meters
            smoothness: Gaussian filter sigma (larger = smoother noise)

        Returns:
            Self for method chaining
        """
        noise = self._rng.normal(0.0, amplitude, size=self._modified_data.shape)

        if smoothness > 0:
            try:
                from scipy.ndimage import gaussian_filter

                noise = gaussian_filter(noise, sigma=smoothness)
            except ImportError:
                pass

        self._modified_data += noise

        return self

    def add_rocks(
        self,
        n_rocks: int = 10,
        height_range: Tuple[float, float] = (3.0, 15.0),
        radius_range: Tuple[float, float] = (5.0, 20.0),
        positions: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "TerrainGenerator":
        """
        添加海底岩石群（作为静态障碍物的替代方案）。

        Args:
            n_rocks: 岩石数量
            height_range: 岩石高度范围 (min, max) 米
            radius_range: 岩石半径范围 (min, max) 米
            positions: 可选的指定位置数组 (n, 2)
            seed: 随机种子
            rng: 随机数生成器，优先级低于 seed

        Returns:
            Self for method chaining
        """
        if seed is not None:
            rng = np.random.default_rng(seed)
        elif rng is None:
            rng = self._rng

        x_min, x_max = self.x_bounds
        y_min, y_max = self.y_bounds

        if positions is not None:
            positions = np.asarray(positions)
            n_rocks = len(positions)
        else:
            margin = max(radius_range) * 2
            x_positions = rng.uniform(x_min + margin, x_max - margin, n_rocks)
            y_positions = rng.uniform(y_min + margin, y_max - margin, n_rocks)
            positions = np.column_stack([x_positions, y_positions])

        for i in range(n_rocks):
            cx, cy = positions[i]
            height = rng.uniform(*height_range)
            radius = rng.uniform(*radius_range)

            shape = rng.choice(["gaussian", "cone", "plateau"], p=[0.5, 0.3, 0.2])

            self.add_seamount(center=(cx, cy), height=height, radius=radius, shape=shape)

        return self

    def add_rock_field(
        self,
        center: Position2D,
        field_radius: float = 50.0,
        n_rocks: int = 20,
        height_range: Tuple[float, float] = (2.0, 10.0),
        radius_range: Tuple[float, float] = (3.0, 12.0),
        density_falloff: bool = True,
        seed: Optional[int] = None,
    ) -> "TerrainGenerator":
        """
        在指定区域添加岩石群（岩石密度从中心向外递减）。

        Args:
            center: 岩石群中心位置 (x, y)
            field_radius: 岩石群分布半径
            n_rocks: 岩石数量
            height_range: 岩石高度范围
            radius_range: 岩石半径范围
            density_falloff: 如果为 True，岩石密度从中心向外递减
            seed: 随机种子

        Returns:
            Self for method chaining
        """
        rng = np.random.default_rng(seed) if seed is not None else self._rng

        cx, cy = center
        positions = []

        for _ in range(n_rocks):
            if density_falloff:
                r = np.abs(rng.normal(0, field_radius / 2))
                r = min(r, field_radius)
            else:
                r = rng.uniform(0, field_radius)

            theta = rng.uniform(0, 2 * np.pi)
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)
            positions.append([x, y])

        return self.add_rocks(
            n_rocks=n_rocks,
            height_range=height_range,
            radius_range=radius_range,
            positions=np.array(positions),
            rng=rng,
        )

    def add_fractal(
        self, scale: float = 10.0, octaves: int = 4, persistence: float = 0.5
    ) -> "TerrainGenerator":
        """
        Add fractal noise for realistic terrain variation.

        Args:
            scale: Overall amplitude in meters
            octaves: Number of noise layers
            persistence: Amplitude decay per octave (0-1)

        Returns:
            Self for method chaining
        """
        fractal = np.zeros_like(self._modified_data)

        x_range = self.x_bounds[1] - self.x_bounds[0]
        y_range = self.y_bounds[1] - self.y_bounds[0]

        for i in range(octaves):
            frequency = 2**i
            amplitude = persistence**i

            nx = self._X * frequency / x_range
            ny = self._Y * frequency / y_range

            noise = (
                np.sin(nx * np.pi) * np.cos(ny * np.pi)
                + np.sin(nx * np.pi * 1.5) * np.cos(ny * np.pi * 1.5)
                + np.sin(nx * np.pi * 2.3) * np.cos(ny * np.pi * 2.3)
            ) / 3

            fractal += amplitude * noise

        self._modified_data += scale * fractal

        return self

    def build(self) -> "Terrain":
        """
        Build and return the modified terrain.

        Returns:
            New Terrain object with all applied modifications
        """

        return Terrain(
            terrain_data=self._modified_data,
            x_bounds=self.x_bounds,
            y_bounds=self.y_bounds,
            resolution=self._modified_data.shape[0],
        )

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
        TerrainGenerator(terrain)
        .add_seamount(center=(50, 0), height=20, radius=30)
        .add_canyon(start=(0, -50), end=(100, -50), depth=15, width=20)
        .add_noise(amplitude=2)
        .build()
    )
"""

from typing import Tuple, Optional
try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal
import numpy as np

# Type alias for position tuple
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
        terrain = TerrainGenerator(base_terrain)
            .add_seamount(center=(50, 50), height=20, radius=30)
            .add_canyon(start=(0, 50), end=(100, 50), depth=15, width=20)
            .add_noise(amplitude=2, smoothness=1)
            .build()
    """

    def __init__(self, terrain: 'Terrain'):
        """
        Initialize generator with base terrain.

        Args:
            terrain: Base Terrain object to modify
        """
        # Import here to avoid circular import
        from .seafloor import Terrain

        self.terrain = terrain
        self._modified_data = terrain.terrain_data.copy()

        # Create coordinate grids
        self._x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[0])
        self._y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[1])
        self._X, self._Y = np.meshgrid(self._x, self._y, indexing='ij')

    def add_seamount(
        self,
        center: Position2D,
        height: float,
        radius: float,
        shape: Literal['gaussian', 'cone', 'plateau'] = 'gaussian'
    ) -> 'TerrainGenerator':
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
        dist = np.sqrt((self._X - cx)**2 + (self._Y - cy)**2)

        if shape == 'gaussian':
            # Gaussian profile: h * exp(-d^2 / (2*sigma^2))
            sigma = radius / 3.0
            feature = height * np.exp(-(dist**2) / (2 * sigma**2))

        elif shape == 'cone':
            # Linear cone: h * (1 - d/r) for d < r
            feature = np.where(
                dist < radius,
                height * (1 - dist / radius),
                0
            )

        elif shape == 'plateau':
            # Flat top with sloped edges
            flat_radius = radius * 0.6
            feature = np.where(
                dist < flat_radius,
                height,
                np.where(
                    dist < radius,
                    height * (1 - (dist - flat_radius) / (radius - flat_radius)),
                    0
                )
            )
        else:
            feature = np.zeros_like(self._X)

        # Add height to seafloor (making z less negative = shallower)
        self._modified_data += feature

        return self

    def add_canyon(
        self,
        start: Position2D,
        end: Position2D,
        depth: float,
        width: float
    ) -> 'TerrainGenerator':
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

        # Vector along canyon
        dx = x1 - x0
        dy = y1 - y0
        length = np.sqrt(dx**2 + dy**2) + 1e-10

        # Unit vectors
        ux, uy = dx / length, dy / length

        # Project each point onto canyon line
        # t = ((X - x0)*dx + (Y - y0)*dy) / length^2
        t = ((self._X - x0) * dx + (self._Y - y0) * dy) / (length**2)
        t = np.clip(t, 0, 1)

        # Closest point on line segment
        closest_x = x0 + t * dx
        closest_y = y0 + t * dy

        # Distance to canyon centerline
        dist_to_line = np.sqrt((self._X - closest_x)**2 + (self._Y - closest_y)**2)

        # V-shaped canyon profile
        half_width = width / 2
        canyon_depth = np.where(
            dist_to_line < half_width,
            depth * (1 - dist_to_line / half_width),
            0
        )

        # Taper at endpoints
        taper = np.sin(t * np.pi)  # 0 at ends, 1 in middle
        canyon_depth *= taper

        # Subtract depth from seafloor (making z more negative = deeper)
        self._modified_data -= canyon_depth

        return self

    def add_ridge(
        self,
        start: Position2D,
        end: Position2D,
        height: float,
        width: float
    ) -> 'TerrainGenerator':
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

        dist_to_line = np.sqrt((self._X - closest_x)**2 + (self._Y - closest_y)**2)

        # Gaussian ridge profile
        sigma = width / 4
        ridge_height = height * np.exp(-(dist_to_line**2) / (2 * sigma**2))

        # Taper at endpoints
        taper = np.sin(t * np.pi)
        ridge_height *= taper

        # Add height to seafloor
        self._modified_data += ridge_height

        return self

    def add_continental_shelf(
        self,
        position: float,
        transition_width: float = 30.0,
        shallow_z: float = -20.0,
        deep_z: float = -80.0,
        direction: Literal['north', 'south', 'east', 'west'] = 'north'
    ) -> 'TerrainGenerator':
        """
        Add a continental shelf transition.

        Creates a smooth transition from shallow water to deep water.

        Args:
            position: Position of shelf edge along the direction axis (meters)
            transition_width: Width of the transition zone (meters)
            shallow_z: Seafloor z on shallow side (negative, closer to 0)
            deep_z: Seafloor z on deep side (negative, more negative)
            direction: Direction of depth increase
                - 'north': Deeper towards +x
                - 'south': Deeper towards -x
                - 'east': Deeper towards +y
                - 'west': Deeper towards -y

        Returns:
            Self for method chaining
        """
        # Choose coordinate axis based on direction
        if direction in ['north', 'south']:
            coord = self._X
        else:
            coord = self._Y

        if direction in ['south', 'west']:
            coord = -coord
            position = -position

        # Sigmoid transition
        steepness = 4 / transition_width
        t = 1 / (1 + np.exp(-steepness * (coord - position)))

        # Interpolate from shallow to deep
        shelf_z = shallow_z + (deep_z - shallow_z) * t

        # Replace terrain data (not additive)
        self._modified_data = shelf_z

        return self

    def add_noise(
        self,
        amplitude: float = 2.0,
        smoothness: float = 1.0
    ) -> 'TerrainGenerator':
        """
        Add random noise for natural roughness.

        Args:
            amplitude: Noise amplitude in meters
            smoothness: Gaussian filter sigma (larger = smoother noise)

        Returns:
            Self for method chaining
        """
        noise = np.random.randn(*self._modified_data.shape) * amplitude

        if smoothness > 0:
            try:
                from scipy.ndimage import gaussian_filter
                noise = gaussian_filter(noise, sigma=smoothness)
            except ImportError:
                pass  # Use unsmoothed noise

        self._modified_data += noise

        return self

    def add_rocks(
        self,
        n_rocks: int = 10,
        height_range: Tuple[float, float] = (3.0, 15.0),
        radius_range: Tuple[float, float] = (5.0, 20.0),
        positions: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ) -> 'TerrainGenerator':
        """
        添加海底岩石群（作为静态障碍物的替代方案）。
        
        岩石是地形的一部分，更符合海洋实际情况。
        悬浮的静态障碍物在海洋中不太现实。
        
        Args:
            n_rocks: 岩石数量
            height_range: 岩石高度范围 (min, max) 米
            radius_range: 岩石半径范围 (min, max) 米
            positions: 可选的指定位置数组 (n, 2)，如果为 None 则随机生成
            seed: 随机种子
            
        Returns:
            Self for method chaining
            
        Example:
            terrain = TerrainGenerator(base_terrain)
                .add_rocks(n_rocks=15, height_range=(5, 12))
                .build()
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 生成或使用指定位置
        if positions is not None:
            positions = np.asarray(positions)
            n_rocks = len(positions)
        else:
            # 随机位置，避开边缘
            margin = max(radius_range) * 2
            x_positions = np.random.uniform(
                self.terrain.x_min + margin, 
                self.terrain.x_max - margin, 
                n_rocks
            )
            y_positions = np.random.uniform(
                self.terrain.y_min + margin, 
                self.terrain.y_max - margin, 
                n_rocks
            )
            positions = np.column_stack([x_positions, y_positions])
        
        # 为每块岩石生成参数并添加
        for i in range(n_rocks):
            cx, cy = positions[i]
            height = np.random.uniform(*height_range)
            radius = np.random.uniform(*radius_range)
            
            # 随机选择岩石形状
            shape = np.random.choice(['gaussian', 'cone', 'plateau'], p=[0.5, 0.3, 0.2])
            
            # 使用 seamount 方法添加岩石（岩石本质上是小型海山）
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
        seed: Optional[int] = None
    ) -> 'TerrainGenerator':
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
        if seed is not None:
            np.random.seed(seed)
        
        cx, cy = center
        positions = []
        
        for _ in range(n_rocks):
            if density_falloff:
                # 使用高斯分布使岩石集中在中心
                r = np.abs(np.random.normal(0, field_radius / 2))
                r = min(r, field_radius)  # 限制在半径内
            else:
                r = np.random.uniform(0, field_radius)
            
            theta = np.random.uniform(0, 2 * np.pi)
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)
            positions.append([x, y])
        
        return self.add_rocks(
            n_rocks=n_rocks,
            height_range=height_range,
            radius_range=radius_range,
            positions=np.array(positions),
            seed=None  # 已经设置过种子
        )

    def add_fractal(
        self,
        scale: float = 10.0,
        octaves: int = 4,
        persistence: float = 0.5
    ) -> 'TerrainGenerator':
        """
        Add fractal noise for realistic terrain variation.

        Uses multiple octaves of noise to create natural-looking variations.

        Args:
            scale: Overall amplitude in meters
            octaves: Number of noise layers
            persistence: Amplitude decay per octave (0-1)

        Returns:
            Self for method chaining
        """
        fractal = np.zeros_like(self._modified_data)

        x_range = self.terrain.x_max - self.terrain.x_min
        y_range = self.terrain.y_max - self.terrain.y_min

        for i in range(octaves):
            frequency = 2**i
            amplitude = persistence**i

            # Normalized coordinates for this octave
            nx = self._X * frequency / x_range
            ny = self._Y * frequency / y_range

            # Simplified noise using sine waves
            noise = (
                np.sin(nx * np.pi) * np.cos(ny * np.pi) +
                np.sin(nx * np.pi * 1.5) * np.cos(ny * np.pi * 1.5) +
                np.sin(nx * np.pi * 2.3) * np.cos(ny * np.pi * 2.3)
            ) / 3

            fractal += amplitude * noise

        self._modified_data += scale * fractal

        return self

    def build(self) -> 'Terrain':
        """
        Build and return the modified terrain.

        Returns:
            New Terrain object with all applied modifications
        """
        from .seafloor import Terrain

        return Terrain(
            terrain_data=self._modified_data,
            x_bounds=(self.terrain.x_min, self.terrain.x_max),
            y_bounds=(self.terrain.y_min, self.terrain.y_max),
            resolution=self._modified_data.shape[0],
            use_ned=True
        )

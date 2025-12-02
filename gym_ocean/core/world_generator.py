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
)


@dataclass
class GeneratedWorld:
    """Container for generated world objects."""
    path: Any  # QPMI path object
    obstacles: List[Any]  # List of Obstacle objects
    current: Any  # OceanEnvironment object
    terrain: Any  # Terrain object
    initial_state: np.ndarray  # Initial vehicle state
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

        Args:
            world_config: World configuration

        Returns:
            GeneratedWorld with all environment objects
        """
        # Set random seed if specified
        if world_config.seed is not None:
            np.random.seed(world_config.seed)

        # Generate components
        path, waypoints = self._generate_path(world_config.path)
        obstacles = self._generate_obstacles(world_config.obstacles, path, waypoints)
        current = self._generate_current(world_config.ocean)
        terrain = self._generate_terrain(world_config.terrain, waypoints)

        # Generate initial state
        initial_state = self._generate_initial_state(path, waypoints, world_config)

        # Metadata
        metadata = {
            'path_type': world_config.path.type,
            'ocean_preset': world_config.ocean.preset,
            'obstacles_preset': world_config.obstacles.preset,
            'terrain_preset': world_config.terrain.preset,
            'n_obstacles': len(obstacles),
            'n_waypoints': len(waypoints) if waypoints is not None else 0,
            'seed': world_config.seed,
        }

        return GeneratedWorld(
            path=path,
            obstacles=obstacles,
            current=current,
            terrain=terrain,
            initial_state=initial_state,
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
        """
        from ..utils.QPMI import QPMI, generate_random_waypoints

        path_type = config.type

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
                # Default straight line
                start = np.array([0, 0, -10])
                end = np.array([100, 0, -10])
                waypoints = np.array([start, start + (end - start) / 2, end])
            return QPMI(waypoints), waypoints

        elif path_type == 'curved':
            # Curved path with some randomness
            n_waypoints = config.n_waypoints
            depth_range = config.depth_range
            spread = config.spread

            waypoints = self._generate_curved_waypoints(
                n_waypoints, depth_range, spread, config.complexity
            )
            return QPMI(waypoints), waypoints

        else:  # 'random_3d' or default
            # Random 3D path
            waypoints = generate_random_waypoints(config.n_waypoints)
            return QPMI(waypoints), waypoints

    def _generate_curved_waypoints(
        self,
        n_waypoints: int,
        depth_range: Tuple[float, float],
        spread: float,
        complexity: str
    ) -> np.ndarray:
        """
        Generate curved path waypoints using sinusoidal pattern with random variations.
        
        Creates a smooth S-curve or wave pattern in 3D space that clearly demonstrates
        path following capability.
        """
        # Complexity affects curvature amplitude
        curvature_scale = {'simple': 0.5, 'medium': 1.0, 'complex': 1.5}.get(complexity, 1.0)

        waypoints = []
        
        # Calculate segment length
        segment_length = spread / max(n_waypoints - 1, 1)

        for i in range(n_waypoints):
            # Progressive x (North)
            x = i * segment_length
            
            # Y with sinusoidal curvature (East)
            # Use sine wave with amplitude proportional to spread
            # Multiple frequencies for more interesting curves
            t = i / max(n_waypoints - 1, 1)  # Normalized parameter [0, 1]
            
            # Primary curve: one full sine wave
            y_curve = curvature_scale * spread * 0.5 * np.sin(2 * np.pi * t)
            
            # Add smaller secondary variation for complexity
            y_variation = curvature_scale * spread * 0.15 * np.sin(4 * np.pi * t + np.pi/4)
            
            # Add small random noise
            y_noise = np.random.uniform(-spread * 0.05, spread * 0.05)
            
            y = y_curve + y_variation + y_noise
            
            # Z (depth) - vary gradually with some randomness
            # Create a wave in depth too for true 3D curve
            z_base = (depth_range[0] + depth_range[1]) / 2  # Middle depth
            z_amplitude = (depth_range[1] - depth_range[0]) / 3  # Amplitude
            z_curve = z_base + z_amplitude * np.sin(np.pi * t)
            z_noise = np.random.uniform(-abs(z_amplitude) * 0.2, abs(z_amplitude) * 0.2)
            
            z = z_curve + z_noise

            waypoints.append([x, y, z])

        return np.array(waypoints)

    def _generate_obstacles(
        self,
        config: ObstacleConfig,
        path: Any,
        waypoints: Optional[np.ndarray]
    ) -> List[Any]:
        """Generate obstacles from configuration."""
        from ..environment.obstacles import Obstacle

        # Use custom obstacles if provided (takes priority)
        if config.custom_obstacles:
            obstacles = []
            for obs_def in config.custom_obstacles:
                pos = np.array(obs_def['position'])
                radius = obs_def.get('radius', 5.0)
                obstacles.append(Obstacle(pos, radius))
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

        # Generate random obstacles
        obstacles = []
        max_attempts = n_obstacles * 10

        for _ in range(max_attempts):
            if len(obstacles) >= n_obstacles:
                break

            # Generate position based on placement strategy
            if config.placement == 'on_path' and path is not None:
                pos = self._generate_obstacle_on_path(path, config)
            elif config.placement == 'around_goal' and waypoints is not None:
                pos = self._generate_obstacle_around_goal(waypoints, config)
            else:
                pos = self._generate_random_obstacle_position(waypoints, config)

            # Generate radius
            radius = np.random.uniform(config.radius_min, config.radius_max)

            # Create obstacle
            obstacle = Obstacle(pos, radius)

            # Check overlap
            if not self._check_obstacle_overlap(obstacle, obstacles, path, waypoints):
                obstacles.append(obstacle)

        return obstacles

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
        config: ObstacleConfig
    ) -> np.ndarray:
        """Generate random obstacle position."""
        if waypoints is not None:
            # Within bounds of waypoints
            mins = waypoints.min(axis=0) - 20
            maxs = waypoints.max(axis=0) + 20
        else:
            mins = np.array([-50, -50, -50])
            maxs = np.array([150, 50, -5])

        pos = np.random.uniform(mins, maxs)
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

    def _generate_current(self, config: OceanConfig) -> Any:
        """Generate ocean current from configuration."""
        from ..environment.ocean import OceanEnvironment
        from ..environment.ocean.configs import get_ocean_preset

        # Get base preset config
        preset = config.preset
        
        # Get preset configuration (returns environment/ocean OceanConfig)
        ocean_config = get_ocean_preset(preset)
        
        # Apply any overrides from world config
        # The world_config.OceanConfig may have additional nested parameters
        # that should override the preset
        overrides = {}
        
        # Check if config has attributes beyond the simple OceanConfig
        if hasattr(config, '__dict__'):
            config_dict = vars(config)
            # Extract parameters that should be passed to the full OceanEnvironment
            for key in ['mean_current', 'eddy_field', 'turbulence', 'seed', 'dt', 'bounds']:
                if key in config_dict and config_dict[key] is not None:
                    overrides[key] = config_dict[key]
        
        # Create ocean environment with preset + overrides
        if overrides:
            current = OceanEnvironment.from_preset(preset, overrides=overrides)
        else:
            current = OceanEnvironment.from_preset(preset)

        return current

    def _generate_terrain(
        self,
        config: TerrainConfig,
        waypoints: Optional[np.ndarray]
    ) -> Any:
        """Generate terrain from configuration."""
        if config.preset is None:
            return None

        from ..environment.terrain import Terrain

        # Determine bounds
        if waypoints is not None:
            x_min = waypoints[:, 0].min() - 50
            x_max = waypoints[:, 0].max() + 50
            y_min = waypoints[:, 1].min() - 50
            y_max = waypoints[:, 1].max() + 50
        else:
            x_min, x_max = -50, 150
            y_min, y_max = -50, 50

        if config.preset == 'flat':
            return Terrain(
                default_depth=config.depth,
                x_bounds=(x_min, x_max),
                y_bounds=(y_min, y_max)
            )

        elif config.preset == 'slope':
            # Generate slope terrain data
            resolution = 50
            x = np.linspace(x_min, x_max, resolution)
            y = np.linspace(y_min, y_max, resolution)
            X, Y = np.meshgrid(x, y)

            slope_rate = np.tan(np.radians(config.slope_angle))
            Z = config.depth + slope_rate * (X - x_min)

            return Terrain(
                terrain_data=Z,
                x_bounds=(x_min, x_max),
                y_bounds=(y_min, y_max)
            )

        elif config.preset in ['hills', 'complex']:
            # Generate random terrain
            try:
                from scipy.ndimage import gaussian_filter

                resolution = 50
                noise = np.random.randn(resolution, resolution) * config.roughness
                smoothed = gaussian_filter(noise, sigma=3)
                Z = config.depth + smoothed

                return Terrain(
                    terrain_data=Z,
                    x_bounds=(x_min, x_max),
                    y_bounds=(y_min, y_max)
                )
            except ImportError:
                # Fallback to flat if scipy not available
                return Terrain(
                    default_depth=config.depth,
                    x_bounds=(x_min, x_max),
                    y_bounds=(y_min, y_max)
                )

        else:
            return Terrain(default_depth=config.depth)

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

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
        from ...utils.QPMI import QPMI
        from ...tasks.path_following.navigation import generate_waypoints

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
                waypoints = generate_waypoints(
                    n_waypoints=config.n_waypoints,
                    mode='straight',
                    depth_range=config.depth_range,
                    spread=config.spread,
                )
            return QPMI(waypoints), waypoints

        elif path_type == 'curved':
            # Curved S-curve path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='curved',
                depth_range=config.depth_range,
                spread=config.spread,
                complexity=config.complexity,
            )
            return QPMI(waypoints), waypoints

        elif path_type == 'helix':
            # Helical path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='helix',
                depth_range=config.depth_range,
                spread=config.spread,
            )
            return QPMI(waypoints), waypoints

        else:  # 'random', 'random_3d' or default
            # Random 3D path
            waypoints = generate_waypoints(
                n_waypoints=config.n_waypoints,
                mode='random',
                depth_range=config.depth_range,
                spread=config.spread,
            )
            return QPMI(waypoints), waypoints

    def _generate_obstacles(
        self,
        config: ObstacleConfig,
        path: Any,
        waypoints: Optional[np.ndarray]
    ) -> List[Any]:
        """Generate obstacles from configuration."""
        from ...environment.obstacles import Obstacle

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
        from ...environment.ocean import OceanEnvironment
        from ...environment.ocean.configs import get_ocean_preset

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
        """Generate terrain from configuration using NED coordinates."""
        if config.preset is None:
            return None

        from ...environment.terrain import Terrain, TerrainPresets

        # Determine bounds based on waypoints
        if waypoints is not None:
            x_min = waypoints[:, 0].min() - 50
            x_max = waypoints[:, 0].max() + 50
            y_min = waypoints[:, 1].min() - 50
            y_max = waypoints[:, 1].max() + 50
        else:
            x_min, x_max = -50, 150
            y_min, y_max = -50, 50

        x_bounds = (x_min, x_max)
        y_bounds = (y_min, y_max)
        resolution = config.resolution

        # Load from file if data source specified
        if config.data_source is not None:
            if config.lon_bounds is not None and config.lat_bounds is not None:
                return Terrain.from_gebco(
                    filepath=config.data_source,
                    lon_bounds=config.lon_bounds,
                    lat_bounds=config.lat_bounds,
                    resolution=resolution
                )
            else:
                return Terrain.from_file(config.data_source, x_bounds, y_bounds)

        # Generate based on preset
        preset = config.preset.lower()

        if preset == 'flat':
            return Terrain.generate_flat(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset == 'slope':
            return Terrain.generate_slope(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                shallow_z=config.shallow_z,
                deep_z=config.deep_z,
                direction=config.slope_direction,
                resolution=resolution
            )

        elif preset == 'seamount':
            return TerrainPresets.seamount_chain(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset == 'canyon':
            return TerrainPresets.submarine_canyon(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset == 'ridge':
            return TerrainPresets.mid_ocean_ridge(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset == 'coastal':
            return TerrainPresets.coastal_waters(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                shore_z=config.shallow_z,
                offshore_z=config.deep_z,
                resolution=resolution
            )

        elif preset == 'abyssal':
            return TerrainPresets.abyssal_plain(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset in ['hills', 'complex']:
            return TerrainPresets.complex(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=config.seafloor_z,
                resolution=resolution
            )

        elif preset == 'custom' and config.features is not None:
            return Terrain.generate_with_features(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                base_z=config.seafloor_z,
                features=config.features,
                resolution=resolution,
                noise_amplitude=config.noise_amplitude
            )

        else:
            # Default to flat terrain
            return Terrain.generate_flat(
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                seafloor_z=config.seafloor_z,
                resolution=resolution
            )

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

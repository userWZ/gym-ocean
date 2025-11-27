"""
Master training scenario with dynamic ocean environment.
Most challenging scenario with obstacles, OU process currents, and Gaussian eddies.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class MasterScenario(BaseScenario):
    """Master scenario with dynamic multi-scale ocean currents."""

    name = "master"
    category = "training"
    description = "Navigation with obstacles and dynamic ocean environment (OU + Gaussian eddies)"
    difficulty = 6  # Highest difficulty

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "master",
            "description": "Navigation with obstacles and dynamic multi-scale ocean currents",
            "difficulty": "master",
            "max_episode_steps": 1500,  # Longer episodes for dynamic environment
            "vehicle_config": {
                "initial_position": [0, 0, -15],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "ocean_preset": "rough_dynamic",  # Use dynamic preset
                "obstacles": [],
                "seafloor": None,
                "n_obstacles": 10
            },
            "task_config": {
                "task_type": "path_following",
                "waypoints": [
                    [0, 0, -15],
                    [75, 50, -20],
                    [150, 25, -15],
                    [200, 75, -25],
                    [250, 50, -20]
                ],
                "tolerance": 5.0
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration with obstacles and dynamic currents."""
        from ....objects.QPMI import QPMI
        from ....environment.obstacles import Obstacle
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [
                [0, 0, -15],
                [75, 50, -20],
                [150, 25, -15],
                [200, 75, -25],
                [250, 50, -20]
            ]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # Create more challenging obstacles
        n_obstacles = self.config.get('environment_config', {}).get('n_obstacles', 10)
        config.obstacles = self._create_obstacles(waypoints, n_obstacles)

        # Create dynamic ocean environment (OU process + Gaussian eddies)
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'rough_dynamic')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': len(config.obstacles),
            'has_current': True,
            'ocean_preset': ocean_preset,
            'features': ['OU_process', 'gaussian_eddies', 'tidal', 'turbulence'],
        }

        return config

    def _create_obstacles(self, waypoints, n_obstacles):
        """Create challenging obstacle field."""
        from ....environment.obstacles import Obstacle

        obstacles = []
        np.random.seed(456)  # Different seed for different pattern

        for i in range(n_obstacles):
            # Mix of path-aligned and random obstacles
            if i < n_obstacles // 2:
                # Path-aligned obstacles
                t = (i + 1) / (n_obstacles // 2 + 1)

                segment_idx = int(t * (len(waypoints) - 1))
                segment_idx = min(segment_idx, len(waypoints) - 2)

                local_t = (t * (len(waypoints) - 1)) - segment_idx
                local_t = min(local_t, 1.0)

                p0 = waypoints[segment_idx]
                p1 = waypoints[segment_idx + 1]
                base_position = p0 + local_t * (p1 - p0)

                # Larger offset for more challenge
                offset = np.random.uniform(-25, 25, size=3)
                offset[2] = np.random.uniform(-10, 5)

                position = base_position + offset
            else:
                # Random obstacles in the region
                position = np.array([
                    np.random.uniform(waypoints[:, 0].min() - 20, waypoints[:, 0].max() + 20),
                    np.random.uniform(waypoints[:, 1].min() - 20, waypoints[:, 1].max() + 20),
                    np.random.uniform(-30, -5)
                ])

            # Varied obstacle sizes
            radius = np.random.uniform(3, 9)

            obstacles.append(Obstacle(position, radius, obstacle_id=i))

        return obstacles


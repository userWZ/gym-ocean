"""
Expert training scenario with obstacles and realistic ocean currents.
Most challenging training scenario combining multiple environmental factors.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class ExpertScenario(BaseScenario):
    """Expert scenario with obstacles and realistic ocean currents."""

    name = "expert"
    category = "training"
    description = "Navigation with obstacles and multi-scale ocean currents"
    difficulty = 5

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "expert",
            "description": "Navigation with obstacles and multi-scale ocean currents",
            "difficulty": "expert",
            "max_episode_steps": 1200,
            "vehicle_config": {
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "ocean_preset": "rough",
                "obstacles": [],
                "seafloor": None,
                "n_obstacles": 8
            },
            "task_config": {
                "task_type": "path_following",
                "waypoints": [[50, 0, -10], [100, 50, -15], [150, 0, -10]],
                "tolerance": 5.0
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration with obstacles and currents."""
        from ....objects.QPMI import QPMI
        from ....environment.obstacles import Obstacle
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -10], [100, 50, -15], [150, 0, -10]]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # Create obstacles
        n_obstacles = self.config.get('environment_config', {}).get('n_obstacles', 8)
        config.obstacles = self._create_obstacles(waypoints, n_obstacles)

        # Create ocean environment with rough preset
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'rough')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': len(config.obstacles),
            'has_current': True,
            'ocean_preset': ocean_preset,
        }

        return config

    def _create_obstacles(self, waypoints, n_obstacles):
        """Create static obstacles along the path."""
        from ....environment.obstacles import Obstacle

        obstacles = []
        np.random.seed(123)

        for i in range(n_obstacles):
            t = (i + 1) / (n_obstacles + 1)

            segment_idx = int(t * (len(waypoints) - 1))
            segment_idx = min(segment_idx, len(waypoints) - 2)

            local_t = (t * (len(waypoints) - 1)) - segment_idx
            local_t = min(local_t, 1.0)

            p0 = waypoints[segment_idx]
            p1 = waypoints[segment_idx + 1]
            base_position = p0 + local_t * (p1 - p0)

            offset = np.random.uniform(-20, 20, size=3)
            offset[2] = np.random.uniform(-8, 3)

            position = base_position + offset
            radius = np.random.uniform(3, 7)

            obstacles.append(Obstacle(position, radius, obstacle_id=i))

        return obstacles

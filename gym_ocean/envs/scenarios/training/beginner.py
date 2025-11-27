"""
Basic training scenario for beginners.
Simple path following without obstacles.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class BeginnerScenario(BaseScenario):
    """Simple training scenario for path following basics."""

    name = "beginner"
    category = "training"
    description = "Basic path following without obstacles"
    difficulty = 1

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "beginner",
            "description": "Basic path following without obstacles",
            "difficulty": "easy",
            "max_episode_steps": 1000,
            "vehicle_config": {
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "current_type": "none",
                "obstacles": [],
                "seafloor": None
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
        """Generate the scenario configuration."""
        from ....objects.QPMI import QPMI
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -10], [100, 50, -15], [150, 0, -10]]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # No obstacles for beginner scenario
        config.obstacles = []

        # Use calm ocean preset (no currents for beginners)
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'calm')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': 0,
            'has_current': False,
            'ocean_preset': ocean_preset,
        }

        return config

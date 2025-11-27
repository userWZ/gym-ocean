"""
Horizontal navigation test scenario.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class HorizontalTestScenario(BaseScenario):
    """Test scenario for horizontal plane navigation."""

    name = "horizontal_test"
    category = "test"
    description = "Horizontal plane navigation test"
    difficulty = 1

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "horizontal_test",
            "description": "Horizontal navigation test in 2D plane",
            "difficulty": "easy",
            "max_episode_steps": 500,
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
                "waypoints": [[30, 0, -10], [30, 30, -10], [0, 30, -10], [0, 0, -10]],
                "tolerance": 3.0
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration."""
        from ....objects.QPMI import QPMI
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration - square path at constant depth
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[30, 0, -10], [30, 30, -10], [0, 30, -10], [0, 0, -10]]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # No obstacles for horizontal test
        config.obstacles = []

        # Use calm preset for horizontal test (no ocean current)
        config.current = OceanEnvironment.from_preset('calm')

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': 0,
            'has_current': False,
            'ocean_preset': 'calm',
            'test_type': 'horizontal_plane',
        }

        return config

"""
Linear motion scenario with simple ocean current.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class LinearMotionScenario(BaseScenario):
    """Scenario with linear motion and constant current."""

    name = "linear_motion"
    category = "moving"
    description = "Navigation with constant ocean current"
    difficulty = 2

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "linear_motion",
            "description": "Navigation with constant ocean current",
            "difficulty": "medium",
            "max_episode_steps": 800,
            "vehicle_config": {
                "initial_position": [0, 0, -15],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "current_type": "simple",
                "ocean_preset": "moderate",
                "obstacles": [],
                "seafloor": None
            },
            "task_config": {
                "task_type": "path_following",
                "waypoints": [[50, 0, -15], [100, 25, -15], [150, 0, -15]],
                "tolerance": 5.0
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration with ocean current."""
        from ....objects.QPMI import QPMI
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -15], [100, 25, -15], [150, 0, -15]]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # No obstacles for linear motion scenario
        config.obstacles = []

        # Create ocean environment with moderate current
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'moderate')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': 0,
            'has_current': True,
            'ocean_preset': ocean_preset,
        }

        return config

"""
Energy efficiency mission scenario.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class EnergyEfficientMission(BaseScenario):
    """Mission focused on energy-efficient navigation."""

    name = "energy_efficient"
    category = "missions"
    description = "Energy-efficient path following mission"
    difficulty = 3

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "energy_efficient",
            "description": "Energy-efficient path following mission",
            "difficulty": "hard",
            "max_episode_steps": 1200,
            "vehicle_config": {
                "initial_position": [0, 0, -20],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "ocean_preset": "moderate",
                "obstacles": [
                    {"position": [75, 25, -20], "radius": 10},
                    {"position": [125, -15, -20], "radius": 8}
                ],
                "seafloor": None
            },
            "task_config": {
                "task_type": "energy_efficiency",
                "waypoints": [[50, 0, -20], [100, 30, -20], [150, 0, -20]],
                "tolerance": 5.0,
                "energy_weight": 0.3
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration with obstacles and current."""
        from ....objects.QPMI import QPMI
        from ....environment.obstacles import Obstacle
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -20], [100, 30, -20], [150, 0, -20]]
        ))

        # Create path using QPMI
        config.path = QPMI(waypoints)

        # Create obstacles from configuration
        obstacle_configs = self.config.get('environment_config', {}).get('obstacles', [])
        config.obstacles = []
        for i, obs_cfg in enumerate(obstacle_configs):
            position = np.array(obs_cfg.get('position', [0, 0, -20]))
            radius = obs_cfg.get('radius', 5.0)
            config.obstacles.append(Obstacle(position, radius, obstacle_id=i))

        # Create ocean environment with moderate current for energy efficiency
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'moderate')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': len(config.obstacles),
            'has_current': True,
            'ocean_preset': ocean_preset,
            'task_type': 'energy_efficiency',
        }

        return config

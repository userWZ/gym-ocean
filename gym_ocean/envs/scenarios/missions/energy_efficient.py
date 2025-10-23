"""
Energy efficiency mission scenario.
"""

from ..base import BaseScenario, ScenarioConfig


class EnergyEfficientMission(BaseScenario):
    """Mission focused on energy-efficient navigation."""
    name = "energy_efficient"

    def __init__(self):
        config = ScenarioConfig(
            name="energy_efficient",
            description="Energy-efficient path following mission",
            difficulty="hard",
            max_episode_steps=1200,
            vehicle_config={
                "initial_position": [0, 0, -20],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            environment_config={
                "current_type": "jonswap",
                "current_config": {
                    "alpha": 0.01,
                    "gamma": 3.3,
                    "peak_frequency": 0.1
                },
                "obstacles": [
                    {"position": [75, 25, -20], "radius": 10},
                    {"position": [125, -15, -20], "radius": 8}
                ],
                "seafloor": None
            },
            task_config={
                "task_type": "energy_efficiency",
                "waypoints": [[50, 0, -20], [100, 30, -20], [150, 0, -20]],
                "tolerance": 5.0,
                "energy_weight": 0.3
            }
        )
        super().__init__(config)
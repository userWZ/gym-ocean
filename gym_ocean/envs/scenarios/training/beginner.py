"""
Basic training scenario for beginners.
Simple path following without obstacles.
"""

from ..base import BaseScenario, ScenarioConfig


class BeginnerScenario(BaseScenario):
    """Simple training scenario for path following basics."""
    name = "beginner"

    def __init__(self):
        config = ScenarioConfig(
            name="beginner",
            description="Basic path following without obstacles",
            difficulty="easy",
            max_episode_steps=1000,
            vehicle_config={
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            environment_config={
                "current_type": "none",
                "obstacles": [],
                "seafloor": None
            },
            task_config={
                "task_type": "path_following",
                "waypoints": [[50, 0, -10], [100, 50, -15], [150, 0, -10]],
                "tolerance": 5.0
            }
        )
        super().__init__(config)
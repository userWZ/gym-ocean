"""
Horizontal navigation test scenario.
"""

from ..base import BaseScenario, ScenarioConfig


class HorizontalTestScenario(BaseScenario):
    """Test scenario for horizontal plane navigation."""
    name = "horizontal_test"

    def __init__(self):
        config = ScenarioConfig(
            name="horizontal_test",
            description="Horizontal navigation test in 2D plane",
            difficulty="easy",
            max_episode_steps=500,
            vehicle_config={
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            environment_config={
                "current_type": "simple",
                "obstacles": [],
                "seafloor": None
            },
            task_config={
                "task_type": "path_following",
                "waypoints": [[30, 0, -10], [30, 30, -10], [0, 30, -10], [0, 0, -10]],
                "tolerance": 3.0
            }
        )
        super().__init__(config)
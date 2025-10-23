"""
Linear motion scenario with simple ocean current.
"""

from ..base import BaseScenario, ScenarioConfig


class LinearMotionScenario(BaseScenario):
    """Scenario with linear motion and constant current."""
    name = "linear_motion"

    def __init__(self):
        config = ScenarioConfig(
            name="linear_motion",
            description="Navigation with constant ocean current",
            difficulty="medium",
            max_episode_steps=800,
            vehicle_config={
                "initial_position": [0, 0, -15],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            environment_config={
                "current_type": "simple",
                "current_config": {
                    "mu": 0.1,
                    "sigma": 0.5,
                    "max_current": 1.0
                },
                "obstacles": [],
                "seafloor": None
            },
            task_config={
                "task_type": "path_following",
                "waypoints": [[50, 0, -15], [100, 25, -15], [150, 0, -15]],
                "tolerance": 5.0
            }
        )
        super().__init__(config)
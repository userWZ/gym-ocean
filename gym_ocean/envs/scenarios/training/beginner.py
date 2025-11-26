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
        # Use provided config or default
        if config is None:
            config = {}

        # Set default configuration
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

        # Merge with provided config
        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate the scenario configuration."""
        config = ScenarioConfig()

        # Get waypoints from configuration
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -10], [100, 50, -15], [150, 0, -10]]
        ))

        # Create path using QPMI if available, otherwise use SimplePath
        try:
            from ....objects.QPMI import QPMI
            config.path = QPMI(waypoints)
        except ImportError:
            config.path = self._create_simple_path(waypoints)

        # No obstacles for beginner scenario
        config.obstacles = []

        # No ocean current for beginner scenario
        config.current = None

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': 0,
            'has_current': False,
        }

        return config

    def _create_simple_path(self, waypoints):
        """Create a simple path object for fallback."""
        class SimplePath:
            def __init__(self, wps):
                self.waypoints = np.asarray(wps)
                self.wps = self.waypoints  # Alias for compatibility
                self.length = np.sum(np.linalg.norm(
                    np.diff(self.waypoints, axis=0), axis=1
                ))

            def __call__(self, s):
                """Get point at arc length s."""
                if s <= 0:
                    return self.waypoints[0].copy()

                cumulative = 0
                for i in range(len(self.waypoints) - 1):
                    segment_length = np.linalg.norm(
                        self.waypoints[i+1] - self.waypoints[i]
                    )
                    if cumulative + segment_length >= s:
                        t = (s - cumulative) / segment_length
                        return (1 - t) * self.waypoints[i] + t * self.waypoints[i+1]
                    cumulative += segment_length

                return self.waypoints[-1].copy()

            def get_endpoint(self):
                return self.waypoints[-1].copy()

            def get_direction_angles(self, s):
                """Get heading and pitch at arc length s."""
                eps = 0.1
                p0 = self(max(0, s - eps))
                p1 = self(min(self.length, s + eps))
                direction = p1 - p0
                norm = np.linalg.norm(direction[:2])
                if norm > 1e-6:
                    heading = np.arctan2(direction[1], direction[0])
                else:
                    heading = 0.0
                pitch = np.arctan2(-direction[2], norm) if norm > 1e-6 else 0.0
                return heading, pitch

            def get_closest_u(self, position, start_index=0):
                """Get closest arc length parameter to position."""
                position = np.asarray(position)
                best_s = 0.0
                best_dist = float('inf')

                # Search along the path
                for s in np.linspace(0, self.length, 100):
                    point = self(s)
                    dist = np.linalg.norm(position - point)
                    if dist < best_dist:
                        best_dist = dist
                        best_s = s

                return best_s

        return SimplePath(waypoints)
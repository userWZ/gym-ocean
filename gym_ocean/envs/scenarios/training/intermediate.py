"""
Intermediate training scenario with static obstacles.
Navigation through obstacle field without currents.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class IntermediateScenario(BaseScenario):
    """Intermediate scenario with static obstacles."""

    name = "intermediate"
    category = "training"
    description = "Path following with static obstacles"
    difficulty = 2

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "intermediate",
            "description": "Navigation through static obstacle field",
            "difficulty": "medium",
            "max_episode_steps": 1000,
            "vehicle_config": {
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "current_type": "none",
                "obstacles": [],  # Will be populated in generate()
                "seafloor": None,
                "n_obstacles": 5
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
        """Generate the scenario configuration with obstacles."""
        from ....environment.obstacles import Obstacle

        config = ScenarioConfig()

        # Create path using QPMI if available, otherwise use simple waypoints
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -10], [100, 50, -15], [150, 0, -10]]
        ))

        try:
            from ....objects.QPMI import QPMI
            config.path = QPMI(waypoints)
        except ImportError:
            # Fallback: create simple path object
            config.path = self._create_simple_path(waypoints)

        # Create obstacles
        n_obstacles = self.config.get('environment_config', {}).get('n_obstacles', 5)
        config.obstacles = self._create_obstacles(waypoints, n_obstacles)

        # No current for intermediate scenario
        config.current = None

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_obstacles': len(config.obstacles),
            'has_current': False,
        }

        return config

    def _create_obstacles(self, waypoints, n_obstacles):
        """Create static obstacles along the path."""
        from ....environment.obstacles import Obstacle

        obstacles = []
        np.random.seed(42)  # Reproducible obstacles

        # Place obstacles between waypoints
        for i in range(n_obstacles):
            # Interpolate position along path
            t = (i + 1) / (n_obstacles + 1)  # Avoid start and end

            # Find which segment
            segment_idx = int(t * (len(waypoints) - 1))
            segment_idx = min(segment_idx, len(waypoints) - 2)

            # Local interpolation within segment
            local_t = (t * (len(waypoints) - 1)) - segment_idx
            local_t = min(local_t, 1.0)

            # Interpolated position
            p0 = waypoints[segment_idx]
            p1 = waypoints[segment_idx + 1]
            base_position = p0 + local_t * (p1 - p0)

            # Add offset perpendicular to path (but not too far)
            offset = np.random.uniform(-15, 15, size=3)
            offset[2] = np.random.uniform(-5, 5)  # Smaller vertical offset

            position = base_position + offset
            radius = np.random.uniform(4, 8)

            obstacles.append(Obstacle(position, radius, obstacle_id=i))

        return obstacles

    def _create_simple_path(self, waypoints):
        """Create a simple path object for fallback."""
        class SimplePath:
            def __init__(self, waypoints):
                self.waypoints = np.asarray(waypoints)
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
                # Simple finite difference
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

        return SimplePath(waypoints)

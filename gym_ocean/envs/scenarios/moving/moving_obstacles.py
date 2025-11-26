"""
Scenario with dynamic moving obstacles.
Tests trajectory tracking with collision avoidance.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class MovingObstaclesScenario(BaseScenario):
    """Scenario with moving obstacles for dynamic avoidance."""

    name = "moving_obstacles"
    category = "moving"
    description = "Navigation with dynamic moving obstacles"
    difficulty = 4

    def __init__(self, config=None):
        if config is None:
            config = {}

        default_config = {
            "name": "moving_obstacles",
            "description": "Navigation with dynamic moving obstacles",
            "difficulty": "hard",
            "max_episode_steps": 1000,
            "vehicle_config": {
                "initial_position": [0, 0, -10],
                "initial_velocity": [0, 0, 0],
                "initial_attitude": [0, 0, 0]
            },
            "environment_config": {
                "ocean_preset": "moderate",
                "obstacles": [],
                "n_static_obstacles": 3,
                "n_moving_obstacles": 4,
                "seafloor": None
            },
            "task_config": {
                "task_type": "path_following",
                "waypoints": [[50, 0, -10], [100, 30, -12], [150, 0, -10]],
                "tolerance": 5.0
            }
        }

        final_config = {**default_config, **config}
        super().__init__(final_config)

    def generate(self):
        """Generate scenario with static and moving obstacles."""
        from ....environment.obstacles import Obstacle, MovingObstacle
        from ....environment.ocean import OceanEnvironment

        config = ScenarioConfig()

        # Create path
        waypoints = np.array(self.config.get('task_config', {}).get(
            'waypoints', [[50, 0, -10], [100, 30, -12], [150, 0, -10]]
        ))

        try:
            from ....objects.QPMI import QPMI
            config.path = QPMI(waypoints)
        except ImportError:
            config.path = self._create_simple_path(waypoints)

        # Create static obstacles
        n_static = self.config.get('environment_config', {}).get('n_static_obstacles', 3)
        config.obstacles = self._create_static_obstacles(waypoints, n_static)

        # Create moving obstacles
        n_moving = self.config.get('environment_config', {}).get('n_moving_obstacles', 4)
        moving_obstacles = self._create_moving_obstacles(waypoints, n_moving)
        config.obstacles.extend(moving_obstacles)

        # Create ocean environment
        ocean_preset = self.config.get('environment_config', {}).get('ocean_preset', 'moderate')
        config.current = OceanEnvironment.from_preset(ocean_preset)

        # Set metadata
        config.metadata = {
            'name': self.name,
            'difficulty': self.difficulty,
            'n_static_obstacles': n_static,
            'n_moving_obstacles': n_moving,
            'has_current': True,
            'ocean_preset': ocean_preset,
        }

        return config

    def _create_static_obstacles(self, waypoints, n_obstacles):
        """Create static obstacles."""
        from ....environment.obstacles import Obstacle

        obstacles = []
        np.random.seed(456)

        for i in range(n_obstacles):
            t = (i + 1) / (n_obstacles + 1)
            segment_idx = min(int(t * (len(waypoints) - 1)), len(waypoints) - 2)
            local_t = (t * (len(waypoints) - 1)) - segment_idx
            local_t = min(local_t, 1.0)

            p0 = waypoints[segment_idx]
            p1 = waypoints[segment_idx + 1]
            base_position = p0 + local_t * (p1 - p0)

            offset = np.random.uniform(-20, 20, size=3)
            offset[2] = np.random.uniform(-5, 5)

            position = base_position + offset
            radius = np.random.uniform(3, 6)

            obstacles.append(Obstacle(position, radius, obstacle_id=i))

        return obstacles

    def _create_moving_obstacles(self, waypoints, n_obstacles):
        """Create moving obstacles that cross the path."""
        from ....environment.obstacles import MovingObstacle

        obstacles = []
        np.random.seed(789)

        for i in range(n_obstacles):
            t = (i + 1) / (n_obstacles + 1)
            segment_idx = min(int(t * (len(waypoints) - 1)), len(waypoints) - 2)
            local_t = (t * (len(waypoints) - 1)) - segment_idx
            local_t = min(local_t, 1.0)

            p0 = waypoints[segment_idx]
            p1 = waypoints[segment_idx + 1]
            path_point = p0 + local_t * (p1 - p0)

            # Start position offset from path
            side = 1 if i % 2 == 0 else -1
            position = path_point + np.array([
                np.random.uniform(-30, 30),
                side * np.random.uniform(20, 40),
                np.random.uniform(-5, 5)
            ])

            # Velocity towards path
            target_direction = path_point - position
            target_direction = target_direction / np.linalg.norm(target_direction)
            speed = np.random.uniform(0.3, 0.8)
            velocity = speed * target_direction

            radius = np.random.uniform(3, 6)

            obstacles.append(MovingObstacle(
                position, velocity, radius,
                obstacle_id=100 + i  # Different ID range for moving obstacles
            ))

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

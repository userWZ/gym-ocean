"""
Obstacle classes for environment simulation.

Provides static and dynamic obstacle implementations for collision detection
and avoidance scenarios.
"""

import numpy as np
from typing import Optional


class Obstacle:
    """
    Static spherical obstacle.

    Attributes:
        position: 3D position [x, y, z]
        radius: Obstacle radius (meters)
    """

    def __init__(
        self,
        position: np.ndarray,
        radius: float = 5.0,
        obstacle_id: Optional[int] = None
    ):
        """
        Initialize static obstacle.

        Args:
            position: 3D position [x, y, z]
            radius: Obstacle radius in meters
            obstacle_id: Optional identifier
        """
        self.position = np.asarray(position, dtype=np.float64)
        self.radius = radius
        self.obstacle_id = obstacle_id

    def distance_to(self, point: np.ndarray) -> float:
        """
        Compute distance from obstacle surface to point.

        Args:
            point: 3D point [x, y, z]

        Returns:
            Distance from obstacle surface (negative if inside)
        """
        center_distance = np.linalg.norm(point - self.position)
        return center_distance - self.radius


class MovingObstacle(Obstacle):
    """
    Dynamic obstacle with linear motion.

    Moves at constant velocity in a specified direction.
    """

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        radius: float = 5.0,
        obstacle_id: Optional[int] = None
    ):
        """
        Initialize moving obstacle.

        Args:
            position: Initial 3D position [x, y, z]
            velocity: 3D velocity [vx, vy, vz]
            radius: Obstacle radius in meters
            obstacle_id: Optional identifier
        """
        super().__init__(position, radius, obstacle_id)
        self.velocity = np.asarray(velocity, dtype=np.float64)
        self.initial_position = self.position.copy()

    def update(self, dt: float) -> None:
        """
        Update obstacle position.

        Args:
            dt: Time step in seconds
        """
        self.position = self.position + self.velocity * dt

    def reset(self) -> None:
        """Reset to initial position."""
        self.position = self.initial_position.copy()


def create_obstacles_on_path(
    path,
    n_obstacles: int = 5,
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    offset_range: float = 15.0,
    seed: Optional[int] = None
) -> list:
    """
    Create static obstacles near a path.

    Args:
        path: Path object with __call__ method
        n_obstacles: Number of obstacles to create
        min_radius: Minimum obstacle radius
        max_radius: Maximum obstacle radius
        offset_range: Max perpendicular offset from path
        seed: Random seed for reproducibility

    Returns:
        List of Obstacle objects
    """
    if seed is not None:
        np.random.seed(seed)

    obstacles = []

    # Distribute obstacles along path (from 20% to 80% of path length)
    if hasattr(path, 'length'):
        path_length = path.length
    else:
        path_length = 100.0  # Default assumption

    positions = np.linspace(0.2 * path_length, 0.8 * path_length, n_obstacles)

    for i, s in enumerate(positions):
        # Get path point
        path_point = path(s)

        # Add random offset perpendicular to path
        offset = np.random.uniform(-offset_range, offset_range, size=3)
        offset[2] = np.random.uniform(-5, 5)  # Smaller vertical offset

        position = path_point + offset
        radius = np.random.uniform(min_radius, max_radius)

        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles


def create_random_obstacles(
    n_obstacles: int = 5,
    bounds: tuple = ((-50, 50), (-50, 50), (-30, -5)),
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    seed: Optional[int] = None
) -> list:
    """
    Create randomly placed static obstacles.

    Args:
        n_obstacles: Number of obstacles
        bounds: ((x_min, x_max), (y_min, y_max), (z_min, z_max))
        min_radius: Minimum obstacle radius
        max_radius: Maximum obstacle radius
        seed: Random seed

    Returns:
        List of Obstacle objects
    """
    if seed is not None:
        np.random.seed(seed)

    obstacles = []

    for i in range(n_obstacles):
        position = np.array([
            np.random.uniform(bounds[0][0], bounds[0][1]),
            np.random.uniform(bounds[1][0], bounds[1][1]),
            np.random.uniform(bounds[2][0], bounds[2][1])
        ])
        radius = np.random.uniform(min_radius, max_radius)
        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles

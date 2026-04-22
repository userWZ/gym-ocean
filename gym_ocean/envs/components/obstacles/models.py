"""
Obstacle classes for environment simulation.

Provides static and dynamic obstacle implementations for collision detection
and avoidance scenarios.
"""

from enum import Enum
from typing import Optional, Dict, Any, List

import numpy as np


class MovementPattern(Enum):
    """Movement patterns for dynamic obstacles."""

    STATIC = "static"
    LINEAR = "linear"
    CIRCULAR = "circular"
    RANDOM_WALK = "random_walk"
    OSCILLATING = "oscillating"
    CURRENT_DRIFT = "current_drift"  # 随洋流漂移
    WAYPOINT_PATH = "waypoint_path"  # 沿航点路径运动


class Obstacle:
    """
    Static spherical obstacle.

    Attributes:
        position: 3D position [x, y, z]
        radius: Obstacle radius (meters)
    """

    shape: str = "sphere"

    def __init__(
        self, position: np.ndarray, radius: float = 5.0, obstacle_id: Optional[int] = None
    ):
        self.position = np.asarray(position, dtype=np.float64)
        self.radius = radius
        self.obstacle_id = obstacle_id

    def distance_to(self, point: np.ndarray) -> float:
        center_distance = np.linalg.norm(point - self.position)
        return center_distance - self.radius

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """
        Ray-sphere intersection.

        Args:
            origin: Ray origin [x, y, z]
            direction: Unit direction vector [dx, dy, dz]

        Returns:
            Distance to hit point, or None if no intersection within the ray's
            forward direction.
        """
        oc = origin - self.position
        b = 2.0 * np.dot(direction, oc)
        c = np.dot(oc, oc) - self.radius * self.radius
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        sqrt_disc = np.sqrt(disc)
        t1 = (-b - sqrt_disc) * 0.5
        t2 = (-b + sqrt_disc) * 0.5
        if t1 >= 0:
            return float(t1)
        if t2 >= 0:
            return float(t2)
        return None

    def return_plot_variables(self) -> List[np.ndarray]:
        u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
        x = self.position[0] + self.radius * np.cos(u) * np.sin(v)
        y = self.position[1] + self.radius * np.sin(u) * np.sin(v)
        z = self.position[2] + self.radius * np.cos(v)
        return [x, y, z]


class CapsuleObstacle:
    """
    Capsule (line-segment + hemispherical caps) obstacle.

    Models pipes, cables, and elongated structures.

    Attributes:
        point_a: Start point of the central axis [x, y, z]
        point_b: End point of the central axis [x, y, z]
        radius: Capsule radius (meters)
    """

    shape: str = "capsule"

    def __init__(
        self,
        point_a: np.ndarray,
        point_b: np.ndarray,
        radius: float = 2.0,
        obstacle_id: Optional[int] = None,
    ):
        self.point_a = np.asarray(point_a, dtype=np.float64)
        self.point_b = np.asarray(point_b, dtype=np.float64)
        self.radius = radius
        self.obstacle_id = obstacle_id
        self._axis = self.point_b - self.point_a
        self._length = np.linalg.norm(self._axis)
        self._dir = self._axis / max(self._length, 1e-12)

    @property
    def position(self) -> np.ndarray:
        return (self.point_a + self.point_b) * 0.5

    def distance_to(self, point: np.ndarray) -> float:
        ap = point - self.point_a
        t = np.clip(np.dot(ap, self._dir) / max(self._length, 1e-12), 0, 1)
        closest = self.point_a + t * self._axis
        return float(np.linalg.norm(point - closest) - self.radius)

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """
        Ray-capsule intersection via ray vs infinite cylinder + clamp to segment
        + test hemispherical caps.
        """
        best_t: Optional[float] = None

        def _update(t_val):
            nonlocal best_t
            if t_val is not None and t_val >= 0:
                if best_t is None or t_val < best_t:
                    best_t = t_val

        _update(self._ray_cylinder(origin, direction))
        _update(self._ray_sphere_at(origin, direction, self.point_a))
        _update(self._ray_sphere_at(origin, direction, self.point_b))
        return best_t

    def _ray_cylinder(self, O: np.ndarray, D: np.ndarray) -> Optional[float]:
        """Ray vs finite cylinder along self._dir."""
        d = self._dir
        oc = O - self.point_a
        D_perp = D - np.dot(D, d) * d
        oc_perp = oc - np.dot(oc, d) * d

        a = np.dot(D_perp, D_perp)
        if a < 1e-12:
            return None
        b = 2.0 * np.dot(D_perp, oc_perp)
        c = np.dot(oc_perp, oc_perp) - self.radius * self.radius
        disc = b * b - 4.0 * a * c
        if disc < 0:
            return None

        sqrt_disc = np.sqrt(disc)
        for sign in (-1, 1):
            t = (-b + sign * sqrt_disc) / (2.0 * a)
            if t < 0:
                continue
            hit = O + t * D
            proj = np.dot(hit - self.point_a, d)
            if 0 <= proj <= self._length:
                return float(t)
        return None

    def _ray_sphere_at(self, O: np.ndarray, D: np.ndarray, center: np.ndarray) -> Optional[float]:
        oc = O - center
        b = 2.0 * np.dot(D, oc)
        c = np.dot(oc, oc) - self.radius * self.radius
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        sqrt_disc = np.sqrt(disc)
        t1 = (-b - sqrt_disc) * 0.5
        if t1 >= 0:
            return float(t1)
        t2 = (-b + sqrt_disc) * 0.5
        if t2 >= 0:
            return float(t2)
        return None

    def return_plot_variables(self) -> List[np.ndarray]:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, 1, 10)
        uu, vv = np.meshgrid(u, v)
        pts = self.point_a[None, None, :] + vv[:, :, None] * self._axis[None, None, :]
        perp1 = np.cross(self._dir, [0, 0, 1] if abs(self._dir[2]) < 0.9 else [1, 0, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(self._dir, perp1)
        offset = self.radius * (np.cos(uu)[:, :, None] * perp1 + np.sin(uu)[:, :, None] * perp2)
        pts = pts + offset
        return [pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]]


class CylinderObstacle:
    """
    Finite cylinder obstacle (no hemispherical caps).

    Models pillars, columns, and structural elements.

    Attributes:
        center: Center of the cylinder [x, y, z]
        axis: Axis direction (unit vector)
        half_height: Half-height along axis (meters)
        radius: Cylinder radius (meters)
    """

    shape: str = "cylinder"

    def __init__(
        self,
        center: np.ndarray,
        axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
        half_height: float = 5.0,
        radius: float = 3.0,
        obstacle_id: Optional[int] = None,
    ):
        self.position = np.asarray(center, dtype=np.float64)
        self.axis = np.asarray(axis, dtype=np.float64)
        self.axis = self.axis / max(np.linalg.norm(self.axis), 1e-12)
        self.half_height = half_height
        self.radius = radius
        self.obstacle_id = obstacle_id

    def distance_to(self, point: np.ndarray) -> float:
        diff = point - self.position
        axial = np.dot(diff, self.axis)
        radial_vec = diff - axial * self.axis
        radial_dist = np.linalg.norm(radial_vec)
        axial_dist_to_cap = max(0, abs(axial) - self.half_height)
        radial_dist_to_surf = max(0, radial_dist - self.radius)
        return float(np.sqrt(axial_dist_to_cap**2 + radial_dist_to_surf**2))

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """Ray-finite-cylinder: lateral surface + two circular end-caps."""
        best_t: Optional[float] = None
        d = self.axis

        def _update(t_val):
            nonlocal best_t
            if t_val is not None and t_val >= 0:
                if best_t is None or t_val < best_t:
                    best_t = t_val

        oc = origin - self.position
        D_perp = direction - np.dot(direction, d) * d
        oc_perp = oc - np.dot(oc, d) * d

        a = np.dot(D_perp, D_perp)
        if a > 1e-12:
            b = 2.0 * np.dot(D_perp, oc_perp)
            c = np.dot(oc_perp, oc_perp) - self.radius * self.radius
            disc = b * b - 4.0 * a * c
            if disc >= 0:
                sqrt_disc = np.sqrt(disc)
                for sign in (-1, 1):
                    t = (-b + sign * sqrt_disc) / (2.0 * a)
                    if t < 0:
                        continue
                    hit = origin + t * direction
                    proj = np.dot(hit - self.position, d)
                    if abs(proj) <= self.half_height:
                        _update(t)
                        break

        for sign in (-1.0, 1.0):
            cap_center = self.position + sign * self.half_height * d
            denom = np.dot(direction, sign * d)
            if abs(denom) < 1e-12:
                continue
            t = np.dot(cap_center - origin, sign * d) / denom
            if t < 0:
                continue
            hit = origin + t * direction
            if np.linalg.norm(hit - cap_center - np.dot(hit - cap_center, d) * d) <= self.radius:
                _update(t)

        return best_t

    def return_plot_variables(self) -> List[np.ndarray]:
        u = np.linspace(0, 2 * np.pi, 20)
        h = np.linspace(-self.half_height, self.half_height, 10)
        uu, hh = np.meshgrid(u, h)
        perp1 = np.cross(self.axis, [0, 0, 1] if abs(self.axis[2]) < 0.9 else [1, 0, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(self.axis, perp1)
        pts = (
            self.position[None, None, :]
            + hh[:, :, None] * self.axis[None, None, :]
            + self.radius * np.cos(uu)[:, :, None] * perp1
            + self.radius * np.sin(uu)[:, :, None] * perp2
        )
        return [pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]]


class MovingObstacle(Obstacle):
    """
    Dynamic obstacle with multiple movement patterns.

    Supports linear, circular, random walk, and oscillating motion.
    """

    def __init__(
        self,
        position: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        radius: float = 5.0,
        obstacle_id: Optional[int] = None,
        movement_pattern: MovementPattern = MovementPattern.LINEAR,
        movement_params: Optional[Dict[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize moving obstacle.

        Args:
            position: Initial 3D position [x, y, z]
            velocity: 3D velocity [vx, vy, vz] or scalar speed
            radius: Obstacle radius in meters
            obstacle_id: Optional identifier
            movement_pattern: Movement pattern (LINEAR, CIRCULAR, etc.)
            movement_params: Movement-specific parameters
        """
        super().__init__(position, radius, obstacle_id)
        self.initial_position = self.position.copy()
        self.movement_pattern = movement_pattern
        self.time = 0.0
        self._rng = rng if rng is not None else np.random.default_rng()

        self._setup_movement(velocity, movement_params)

    def _setup_movement(
        self, velocity: Optional[np.ndarray], movement_params: Optional[Dict[str, Any]]
    ) -> None:
        """Configure movement parameters based on pattern."""
        if movement_params is None:
            movement_params = {}
        self.movement_params = movement_params

        if self.movement_pattern == MovementPattern.STATIC:
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.LINEAR:
            if velocity is None:
                velocity = np.array([1.0, 0.0, 0.0])
            if np.isscalar(velocity):
                direction = self._rng.standard_normal(3)
                direction = direction / np.linalg.norm(direction)
                self.velocity = direction * velocity
            else:
                self.velocity = np.asarray(velocity, dtype=np.float64)

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.radius_circular = movement_params.get("radius", 10.0)
            axis = movement_params.get("axis", [0, 0, 1])
            self.axis = np.array(axis, dtype=np.float64)
            self.axis = self.axis / np.linalg.norm(self.axis)
            self.center = np.array(
                movement_params.get("center", self.initial_position), dtype=np.float64
            )
            self.phase = 0.0
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.change_direction_interval = movement_params.get("change_interval", 5.0)
            self.last_direction_change = 0.0
            direction = self._rng.standard_normal(3)
            self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            if velocity is None:
                velocity = np.array([1.0, 0.0, 0.0])
            self.velocity_amplitude = np.asarray(velocity, dtype=np.float64)
            self.frequency = movement_params.get("frequency", 0.5)
            self.phase_offset = movement_params.get("phase_offset", 0.0)
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            # 随洋流漂移 - 速度由外部洋流提供
            self.current_coupling = movement_params.get("current_coupling", 0.8)
            self.base_drift = movement_params.get("base_drift", np.zeros(3))
            self.velocity = np.array(self.base_drift, dtype=np.float64)
            self._current_velocity = np.zeros(3)  # 由外部设置

        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            # 沿航点路径运动
            waypoints = movement_params.get("waypoints", None)
            if waypoints is None:
                waypoints = [self.initial_position, self.initial_position + [50, 0, 0]]
            self.waypoints = np.array(waypoints, dtype=np.float64)
            self.current_waypoint_idx = 0
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.loop = movement_params.get("loop", True)
            self._update_waypoint_velocity()

    def update(self, dt: float) -> None:
        """
        Update obstacle position based on movement pattern.

        Args:
            dt: Time step in seconds
        """
        self.time += dt

        if self.movement_pattern == MovementPattern.STATIC:
            pass

        elif self.movement_pattern == MovementPattern.LINEAR:
            self.position = self.position + self.velocity * dt

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            angle = self.velocity_magnitude * self.time / self.radius_circular + self.phase

            # Create two vectors perpendicular to axis for circular motion
            if abs(self.axis[0]) < 0.9:
                u = np.cross(self.axis, [1, 0, 0])
            else:
                u = np.cross(self.axis, [0, 1, 0])
            u = u / np.linalg.norm(u)
            v = np.cross(self.axis, u)

            offset = self.radius_circular * (u * np.cos(angle) + v * np.sin(angle))
            self.position = self.center + offset

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            if self.time - self.last_direction_change >= self.change_direction_interval:
                direction = self._rng.standard_normal(3)
                self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude
                self.last_direction_change = self.time
            self.position = self.position + self.velocity * dt

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            offset = self.velocity_amplitude * np.sin(
                2 * np.pi * self.frequency * self.time + self.phase_offset
            )
            self.position = self.initial_position + offset

        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            # 漂移 = 基础漂移 + 洋流耦合
            drift_velocity = self.base_drift + self.current_coupling * self._current_velocity
            self.position = self.position + drift_velocity * dt
            self.velocity = drift_velocity

        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            # 沿航点移动
            if self.current_waypoint_idx < len(self.waypoints):
                target = self.waypoints[self.current_waypoint_idx]
                direction = target - self.position
                distance = np.linalg.norm(direction)

                if distance < self.velocity_magnitude * dt * 2:
                    # 到达航点，切换到下一个
                    self.current_waypoint_idx += 1
                    if self.current_waypoint_idx >= len(self.waypoints) and self.loop:
                        self.current_waypoint_idx = 0
                    self._update_waypoint_velocity()
                else:
                    self.position = self.position + self.velocity * dt

    def reset(self) -> None:
        """Reset to initial position and time."""
        self.position = self.initial_position.copy()
        self.time = 0.0
        if self.movement_pattern == MovementPattern.RANDOM_WALK:
            self.last_direction_change = 0.0
            direction = self._rng.standard_normal(3)
            self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude
        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            self.current_waypoint_idx = 0
            self._update_waypoint_velocity()
        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            self._current_velocity = np.zeros(3)
            self.velocity = np.array(self.base_drift, dtype=np.float64)

    def set_current_velocity(self, current_velocity: np.ndarray) -> None:
        """
        Set the current velocity for CURRENT_DRIFT mode.

        Args:
            current_velocity: 3D current velocity [vx, vy, vz]
        """
        if self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            self._current_velocity = np.asarray(current_velocity[:3], dtype=np.float64)

    def _update_waypoint_velocity(self) -> None:
        """Update velocity direction towards current waypoint."""
        if self.movement_pattern != MovementPattern.WAYPOINT_PATH:
            return
        if self.current_waypoint_idx >= len(self.waypoints):
            self.velocity = np.zeros(3)
            return

        target = self.waypoints[self.current_waypoint_idx]
        direction = target - self.position
        distance = np.linalg.norm(direction)
        if distance > 1e-6:
            self.velocity = (direction / distance) * self.velocity_magnitude
        else:
            self.velocity = np.zeros(3)

    def return_plot_variables(self) -> List[np.ndarray]:
        """
        Generate mesh grid for 3D sphere visualization.

        Returns:
            List of [X, Y, Z] mesh grids for plotting
        """
        u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
        x = self.position[0] + self.radius * np.cos(u) * np.sin(v)
        y = self.position[1] + self.radius * np.sin(u) * np.sin(v)
        z = self.position[2] + self.radius * np.cos(v)
        return [x, y, z]


def create_obstacles_on_path(
    path,
    n_obstacles: int = 5,
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    offset_range: float = 15.0,
    seed: Optional[int] = None,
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
    rng = np.random.default_rng(seed)

    obstacles = []

    # Distribute obstacles along path (from 20% to 80% of path length)
    if hasattr(path, "length"):
        path_length = path.length
    else:
        path_length = 100.0  # Default assumption

    positions = np.linspace(0.2 * path_length, 0.8 * path_length, n_obstacles)

    for i, s in enumerate(positions):
        # Get path point
        path_point = path(s)

        # Add random offset perpendicular to path
        offset = rng.uniform(-offset_range, offset_range, size=3)
        offset[2] = rng.uniform(-5, 5)  # Smaller vertical offset

        position = path_point + offset
        radius = rng.uniform(min_radius, max_radius)

        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles


def create_random_obstacles(
    n_obstacles: int = 5,
    bounds: tuple = ((-50, 50), (-50, 50), (-30, -5)),
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    seed: Optional[int] = None,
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
    rng = np.random.default_rng(seed)

    obstacles = []

    for i in range(n_obstacles):
        position = np.array(
            [
                rng.uniform(bounds[0][0], bounds[0][1]),
                rng.uniform(bounds[1][0], bounds[1][1]),
                rng.uniform(bounds[2][0], bounds[2][1]),
            ]
        )
        radius = rng.uniform(min_radius, max_radius)
        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles

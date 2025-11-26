"""
Protocol definitions for gym-ocean interfaces.

This module defines typing protocols (structural subtyping) for key interfaces
used throughout the codebase. Using protocols instead of abstract base classes
allows for duck typing while maintaining type safety.

These protocols replace the use of `any` type hints in navigation and tracking modules.
"""

from typing import Protocol, Tuple, runtime_checkable

import numpy as np


@runtime_checkable
class PathProtocol(Protocol):
    """
    Protocol for path objects used in path following.

    A path is a geometric curve parameterized by arc length u ∈ [0, L].
    """

    @property
    def length(self) -> float:
        """Total path length."""
        ...

    @property
    def waypoints(self) -> np.ndarray:
        """Nx3 array of waypoints."""
        ...

    def __call__(self, u: float) -> np.ndarray:
        """
        Get position at path parameter u.

        Args:
            u: Path parameter (arc length)

        Returns:
            3D position [x, y, z]
        """
        ...

    def get_direction_angles(self, u: float) -> Tuple[float, float]:
        """
        Get path direction angles at parameter u.

        Args:
            u: Path parameter (arc length)

        Returns:
            Tuple of (heading_angle, pitch_angle) in radians
        """
        ...

    def get_closest_u(
        self,
        position: np.ndarray,
        hint_index: int = 0
    ) -> float:
        """
        Find the closest path parameter to a given position.

        Args:
            position: 3D position [x, y, z]
            hint_index: Hint for search starting point (e.g., current waypoint)

        Returns:
            Closest path parameter u
        """
        ...


@runtime_checkable
class TrajectoryProtocol(Protocol):
    """
    Protocol for trajectory objects used in trajectory tracking.

    A trajectory is a time-parameterized path: position as a function of time.
    Unlike paths, trajectories also specify desired velocity and acceleration.
    """

    @property
    def duration(self) -> float:
        """Total trajectory duration in seconds."""
        ...

    @property
    def start_time(self) -> float:
        """Trajectory start time."""
        ...

    @property
    def end_time(self) -> float:
        """Trajectory end time."""
        ...

    def position(self, t: float) -> np.ndarray:
        """
        Get desired position at time t.

        Args:
            t: Time in seconds

        Returns:
            3D position [x, y, z]
        """
        ...

    def velocity(self, t: float) -> np.ndarray:
        """
        Get desired velocity at time t.

        Args:
            t: Time in seconds

        Returns:
            3D velocity [vx, vy, vz]
        """
        ...

    def acceleration(self, t: float) -> np.ndarray:
        """
        Get desired acceleration at time t.

        Args:
            t: Time in seconds

        Returns:
            3D acceleration [ax, ay, az]
        """
        ...

    def attitude(self, t: float) -> np.ndarray:
        """
        Get desired attitude at time t.

        Args:
            t: Time in seconds

        Returns:
            Attitude [roll, pitch, yaw] in radians
        """
        ...

    def is_complete(self, t: float) -> bool:
        """
        Check if trajectory is complete at time t.

        Args:
            t: Time in seconds

        Returns:
            True if t >= end_time
        """
        ...


@runtime_checkable
class ObstacleProtocol(Protocol):
    """
    Protocol for obstacle objects.

    Obstacles are represented as spheres with position and radius.
    """

    @property
    def position(self) -> np.ndarray:
        """3D position of obstacle center [x, y, z]."""
        ...

    @property
    def radius(self) -> float:
        """Obstacle radius in meters."""
        ...


@runtime_checkable
class MovingObstacleProtocol(ObstacleProtocol, Protocol):
    """
    Protocol for moving obstacles.

    Extends ObstacleProtocol with an update method for time-stepping.
    """

    def update(self, dt: float) -> None:
        """
        Update obstacle position for one timestep.

        Args:
            dt: Time step in seconds
        """
        ...


@runtime_checkable
class CurrentModelProtocol(Protocol):
    """
    Protocol for ocean current models.

    Current models provide spatially and temporally varying velocity fields.
    """

    def reset(self) -> None:
        """Reset current model state."""
        ...

    def simulate_step(self) -> None:
        """Advance current simulation by one timestep."""
        ...

    def __call__(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        Get current velocity in body frame.

        Args:
            vehicle_state: Vehicle state [x, y, z, roll, pitch, yaw, ...]

        Returns:
            6D current velocity [u_c, v_c, w_c, 0, 0, 0]
        """
        ...


@runtime_checkable
class VehicleProtocol(Protocol):
    """
    Protocol for vehicle objects (AUV, etc.).

    Defines the minimal interface required by environment and navigation systems.
    """

    @property
    def position(self) -> np.ndarray:
        """3D position [x, y, z] in world frame."""
        ...

    @property
    def velocity(self) -> np.ndarray:
        """3D velocity in world frame."""
        ...

    @property
    def attitude(self) -> np.ndarray:
        """Attitude [roll, pitch, yaw] in radians."""
        ...

    @property
    def relative_velocity(self) -> np.ndarray:
        """Velocity in body frame [u, v, w]."""
        ...

    @property
    def angular_velocity(self) -> np.ndarray:
        """Angular velocity [p, q, r] in body frame."""
        ...

    @property
    def heading(self) -> float:
        """Heading (yaw) angle in radians."""
        ...

    @property
    def pitch(self) -> float:
        """Pitch angle in radians."""
        ...

    @property
    def roll(self) -> float:
        """Roll angle in radians."""
        ...

    @property
    def safety_radius(self) -> float:
        """Safety radius for collision detection."""
        ...

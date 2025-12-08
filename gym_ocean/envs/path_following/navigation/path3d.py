"""
3D Path class for AUV path tracking tasks.
"""

from typing import List, Tuple, Union, Optional

import numpy as np
from scipy.optimize import fminbound

from ....utils import geomutils as geom


class Path3D:
    """
    3D path processing class for AUV path tracking tasks.

    Builds a continuous parametric path from waypoint sequence, supporting
    point calculation, nearest point finding, and direction angle retrieval.
    """

    PLOT_SAMPLING_POINTS = 10000
    OPTIMIZATION_TOLERANCE = 1e-6
    OPTIMIZATION_MAX_FUN = 10000
    MIN_SEGMENT_LENGTH = 50.0
    MAX_SEGMENT_LENGTH = 100.0
    AZIMUTH_STD_DEV = 0.5 * np.pi / 6
    ELEVATION_STD_DEV = 0.5 * np.pi / 6

    def __init__(self, waypoints: Union[List[List[float]], np.ndarray]) -> None:
        """
        Initialize 3D path object.

        Args:
            waypoints: List of waypoints, each as [x, y, z] coordinates
        """
        waypoints_array = np.array(waypoints, dtype=float)

        if waypoints_array.ndim != 2 or waypoints_array.shape[1] != 3:
            raise ValueError("Waypoints must be a 2D array with shape (N, 3)")

        if len(waypoints_array) < 2:
            raise ValueError("At least 2 waypoints are required to define a path")

        self.waypoints: np.ndarray = waypoints_array
        self.nwaypoints: int = len(waypoints_array)
        self.segment_lengths: np.ndarray = self._compute_segment_lengths()
        self.length: float = float(np.sum(self.segment_lengths))
        self.azimuth_angles: np.ndarray = np.array([])
        self.elevation_angles: np.ndarray = np.array([])

        self._compute_direction_angles()

    def __call__(self, s: float) -> np.ndarray:
        """Calculate point coordinates on path using arc length parameter."""
        if s < 0:
            s = 0
        elif s > self.length:
            s = self.length

        seg_start, seg_index = self._find_segment(s)

        alpha = self.azimuth_angles[seg_index]
        beta = self.elevation_angles[seg_index]

        seg_distance = s - seg_start
        x_start, y_start, z_start = self.waypoints[seg_index]

        x = x_start + seg_distance * np.cos(alpha) * np.cos(beta)
        y = y_start + seg_distance * np.sin(alpha) * np.cos(beta)
        z = z_start - seg_distance * np.sin(beta)

        return np.array([x, y, z])

    def _find_segment(self, s: float) -> Tuple[float, int]:
        """Find path segment containing arc length parameter s."""
        seg_start = 0.0

        for i, segment_length in enumerate(self.segment_lengths):
            if s <= seg_start + segment_length:
                return seg_start, i
            seg_start += segment_length

        return seg_start, i

    def _compute_direction_angles(self) -> None:
        """Compute direction angles for parametric path representation."""
        diff = np.diff(self.waypoints, axis=0)

        azimuth_angles = []
        elevation_angles = []

        for i in range(self.nwaypoints - 1):
            derivative = diff[i] / self.segment_lengths[i]

            alpha = np.arctan2(derivative[1], derivative[0])

            horizontal_distance = np.sqrt(derivative[0]**2 + derivative[1]**2)
            beta = np.arctan2(-derivative[2], horizontal_distance)

            azimuth_angles.append(geom.ssa(alpha))
            elevation_angles.append(geom.ssa(beta))

        self.azimuth_angles = np.array(azimuth_angles)
        self.elevation_angles = np.array(elevation_angles)

    def plot_path(self, num_points: Optional[int] = None):
        """Plot 3D path visualization."""
        import matplotlib.pyplot as plt
        
        if num_points is None:
            num_points = self.PLOT_SAMPLING_POINTS

        s_values = np.linspace(0, self.length, num_points)
        points = np.array([self(s) for s in s_values])

        ax = plt.axes(projection='3d')
        ax.plot(points[:, 0], points[:, 1], points[:, 2],
                'b-', linewidth=2, label='Reference Path')
        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Down [m]')
        ax.legend()

        return ax

    def get_closest_s(self, position: Union[List[float], np.ndarray]) -> float:
        """Find arc length parameter of closest point on path to given position."""
        position_array = np.array(position, dtype=float)
        if position_array.shape != (3,):
            raise ValueError("Position must be a 3-element array [x, y, z]")

        s = fminbound(
            lambda s: np.linalg.norm(self(s) - position_array),
            x1=0, x2=self.length,
            xtol=self.OPTIMIZATION_TOLERANCE,
            maxfun=self.OPTIMIZATION_MAX_FUN
        )
        return float(s)

    # Alias for compatibility
    get_closest_u = get_closest_s

    def get_closest_point(self, position: Union[List[float], np.ndarray]) -> np.ndarray:
        """Find coordinates of closest point on path to given position."""
        s = self.get_closest_s(position)
        return self(s)

    def _compute_segment_lengths(self) -> np.ndarray:
        """Compute lengths of path segments."""
        diff = np.diff(self.waypoints, axis=0)
        segment_lengths = np.sqrt(np.sum(diff**2, axis=1))
        return segment_lengths

    def get_endpoint(self) -> np.ndarray:
        """Get path endpoint coordinates."""
        return self(self.length)

    def get_direction_angles(self, s: float) -> Tuple[float, float]:
        """Get direction angles at specified arc length parameter."""
        _, seg_index = self._find_segment(s)
        return self.azimuth_angles[seg_index], self.elevation_angles[seg_index]

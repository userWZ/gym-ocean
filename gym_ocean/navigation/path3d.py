from typing import List, Tuple, Union, Optional

import numpy as np
import numpy.linalg as linalg
import matplotlib.pyplot as plt
from scipy.optimize import fminbound
from mpl_toolkits.mplot3d import Axes3D

import gym_ocean.utils.geomutils as geom


class Path3D:
    """
    3D path processing class for AUV path tracking tasks.

    Builds a continuous parametric path from waypoint sequence, supporting
    point calculation, nearest point finding, and direction angle retrieval.

    Path modeling:
    - Piecewise linear interpolation between waypoints
    - Parametric representation using arc length parameter s ∈ [0, L]
    - Spherical coordinates with azimuth and elevation angles

    Coordinate system:
    - x-axis: North
    - y-axis: East
    - z-axis: Down (negative values indicate ascent)
    """

    # Class constants
    PLOT_SAMPLING_POINTS = 10000
    OPTIMIZATION_TOLERANCE = 1e-6
    OPTIMIZATION_MAX_FUN = 10000
    MIN_SEGMENT_LENGTH = 50.0
    MAX_SEGMENT_LENGTH = 100.0

    # Random waypoint generation parameters
    AZIMUTH_STD_DEV = 0.5 * np.pi / 6  # Standard deviation for azimuth angles
    ELEVATION_STD_DEV = 0.5 * np.pi / 6  # Standard deviation for elevation angles
    def __init__(self, waypoints: Union[List[List[float]], np.ndarray]) -> None:
        """
        Initialize 3D path object.

        Args:
            waypoints: List of waypoints, each as [x, y, z] coordinates
                Example: [[0,0,0], [100,50,-10], [200,0,-20]]

        Raises:
            ValueError: If waypoints are invalid or insufficient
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
        """
        Calculate point coordinates on path using arc length parameter.

        Uses parametric representation to calculate 3D coordinates at any position
        along the path. By determining the path segment from arc length parameter s,
        computes coordinates using spherical coordinate geometry.

        Args:
            s: Arc length parameter [m], range [0, self.length]
               s=0 corresponds to start point, s=self.length to end point

        Returns:
            3D coordinates [x, y, z] of the point on the path

        Note:
            - If s exceeds [0, length] range, returns nearest endpoint coordinates
            - This method enables AUV to track entire path using single parameter s
        """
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
        """
        Find path segment containing arc length parameter s.

        Maps global arc length parameter to specific path segment by accumulating
        segment lengths until finding the segment containing s.

        Args:
            s: Arc length parameter [m]

        Returns:
            Tuple of (segment_start, segment_index):
                - segment_start: Starting arc length position of the segment
                - segment_index: Index of the path segment (0 to nwaypoints-2)
        """
        seg_start = 0.0

        for i, segment_length in enumerate(self.segment_lengths):
            if s <= seg_start + segment_length:
                return seg_start, i
            seg_start += segment_length

        return seg_start, i


    def _compute_direction_angles(self) -> None:
        """
        Compute direction angles for parametric path representation.

        Calculates azimuth and elevation angles for each path segment used in
        parametric path representation. Direction angles are computed from
        direction vectors between consecutive waypoints using spherical coordinates.

        Angle definitions:
        - Azimuth α = 0: North direction
        - Azimuth α = π/2: East direction
        - Elevation β > 0: Descending
        - Elevation β < 0: Ascending

        Note: z-axis points down, so -dz is used for elevation calculation
        """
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


    def plot_path(self, num_points: Optional[int] = None) -> Axes3D:
        """
        Plot 3D path visualization.

        Generates 3D visualization of the path for validation and debugging.
        Creates smooth path curves by densely sampling points along the path.

        Args:
            num_points: Number of sampling points (optional, defaults to class constant)

        Returns:
            3D axes object for further customization

        Features:
            - High-resolution sampling for smooth path display
            - Coordinate axes: x(North), y(East), z(Down)
            - Can be overlaid with other 3D objects (obstacles, AUV trajectory)
        """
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
        """
        Find arc length parameter of closest point on path to given position.

        Uses numerical optimization to find arc length parameter s corresponding to
        the point on path closest to given position. Important for lateral error
        calculation in path tracking control.

        Args:
            position: Target position coordinates [x, y, z]

        Returns:
            Arc length parameter s [m] of closest point

        Optimization parameters:
            - Search range: [0, self.length]
            - Tolerance: 1e-6 (high precision)
            - Max function evaluations: 10000 (prevents infinite loops)

        Applications:
            - Calculate AUV lateral deviation from reference path
            - Path tracking controller error computation
            - Path progress assessment
        """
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

    def get_closest_point(self, position: Union[List[float], np.ndarray]) -> np.ndarray:
        """
        Find coordinates of closest point on path to given position.

        Combines get_closest_s() and __call__() methods to directly return
        coordinates of closest point on path. Common helper method for path tracking.

        Args:
            position: Target position coordinates [x, y, z]

        Returns:
            Coordinates [x, y, z] of closest point on path

        Applications:
            - Visualize AUV position relative to reference path
            - Calculate lateral deviation vector
            - Path tracking performance evaluation
        """
        s = self.get_closest_s(position)
        return self(s)

    def _compute_segment_lengths(self) -> np.ndarray:
        """
        Compute lengths of path segments.

        Calculates Euclidean distances between consecutive waypoints used in
        path parametrization and arc length parameter computation.

        Returns:
            Array of segment lengths, shape (nwaypoints-1,)

        Formula:
            length_i = √[(x_{i+1}-x_i)² + (y_{i+1}-y_i)² + (z_{i+1}-z_i)²]
        """
        diff = np.diff(self.waypoints, axis=0)
        segment_lengths = np.sqrt(np.sum(diff**2, axis=1))
        return segment_lengths

    def get_endpoint(self) -> np.ndarray:
        """
        Get path endpoint coordinates.

        Returns coordinates of the last point on path, equivalent to
        calling self(self.length). Convenience method for accessing path target.

        Returns:
            Coordinates [x, y, z] of path endpoint

        Applications:
            - Check if AUV has reached target point
            - Calculate mission completion
            - Path planning validation
        """
        return self(self.length)

    
    def get_direction_angles(self, s: float) -> Tuple[float, float]:
        """
        Get direction angles at specified arc length parameter.

        Returns azimuth and elevation angles at arc length parameter s position.
        These angles are used for AUV attitude control and path tracking.

        Args:
            s: Arc length parameter [m]

        Returns:
            Tuple of (azimuth_angle, elevation_angle):
                - azimuth_angle: Azimuth angle [rad], range [-π, π]
                - elevation_angle: Elevation angle [rad], range [-π, π]

        Angle meanings:
        - Azimuth: Horizontal angle relative to north
          * 0: North
          * π/2: East
          * π/-π: South
          * -π/2: West
        - Elevation: Vertical angle relative to horizontal
          * 0: Horizontal
          * >0: Descending
          * <0: Ascending
        """
        _, seg_index = self._find_segment(s)
        return self.azimuth_angles[seg_index], self.elevation_angles[seg_index]


def generate_random_waypoints(nwaypoints: int) -> List[np.ndarray]:
    """
    Generate random 3D waypoint sequence.

    Creates random 3D path waypoint sequence for AUV path tracking training
    and testing. Path starts from origin, generating subsequent waypoints
    through random directions and distances to form natural 3D path trajectory.

    Args:
        nwaypoints: Total number of waypoints (including starting point)

    Returns:
        List of waypoints, each as numpy array [x, y, z]

    Path generation features:
    - Starting point: Fixed at origin [0, 0, 0]
    - Direction angle distribution: Normal distribution with ±30° standard deviation
    - Segment length: 50-100m uniform random distribution
    - Path smoothness: Small angle variations ensure path continuity

    Statistical properties:
    - Azimuth: μ=0, σ=π/12 (approximately ±15°)
    - Elevation: μ=0, σ=π/12 (approximately ±15°)
    - Segment length: [50, 100)m uniform distribution

    Applications:
    - Reinforcement learning training scenario generation
    - Path tracking algorithm testing
    - Simulation environment path diversification
    """
    if nwaypoints < 2:
        raise ValueError("At least 2 waypoints are required")

    waypoints = [np.array([0.0, 0.0, 0.0])]

    for i in range(nwaypoints - 1):
        azimuth = np.random.normal(0, Path3D.AZIMUTH_STD_DEV)
        elevation = np.random.normal(0, Path3D.ELEVATION_STD_DEV)

        dist = np.random.uniform(Path3D.MIN_SEGMENT_LENGTH, Path3D.MAX_SEGMENT_LENGTH)

        current_pos = waypoints[i]
        new_pos = np.array([
            current_pos[0] + dist * np.cos(azimuth) * np.cos(elevation),
            current_pos[1] + dist * np.sin(azimuth) * np.cos(elevation),
            current_pos[2] - dist * np.sin(elevation)
        ])

        waypoints.append(new_pos)

    return waypoints

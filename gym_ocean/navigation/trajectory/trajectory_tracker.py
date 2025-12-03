"""
Trajectory tracking module for time-parameterized trajectory following.

This module implements trajectory tracking control, which differs from path following:
- Path Following: Follows a geometric path without time constraints
- Trajectory Tracking: Follows a time-parameterized trajectory (position + velocity)

The tracker computes both position and velocity errors and provides
desired acceleration commands using PD control with optional feedforward.

Key differences from PathFollower:
1. Uses time parameter t instead of path parameter s
2. Tracks both position AND velocity
3. Computes 3D position errors (not just cross-track/altitude)
4. Provides acceleration commands (not just heading/pitch)
"""

from typing import Any, Dict, Optional, Tuple, Union, TYPE_CHECKING

import numpy as np

from ...utils import geomutils

if TYPE_CHECKING:
    from ..core.protocols import TrajectoryProtocol


class TrajectoryTracker:
    """
    Trajectory tracking controller with PD control and feedforward.
    
    Computes:
    - 3D position error·
    - 3D velocity error
    - Desired acceleration command
    - Attitude errors
    
    Control law:
        a_desired = a_d(t) - K_p * e_p - K_d * e_v
    
    where:
        e_p = p(t) - p_d(t)  : position error
        e_v = v(t) - v_d(t)  : velocity error
        a_d(t)               : desired acceleration (feedforward)
    """
    
    def __init__(
        self,
        K_p: Optional[Union[float, np.ndarray]] = None,
        K_d: Optional[Union[float, np.ndarray]] = None,
        use_feedforward: bool = True
    ):
        """
        Initialize trajectory tracker.
        
        Args:
            K_p: Position error gain matrix (3x3) or scalar
                 Default: diag([1.0, 1.0, 1.0])
            K_d: Velocity error gain matrix (3x3) or scalar
                 Default: diag([2.0, 2.0, 2.0])
            use_feedforward: Whether to use acceleration feedforward
        """
        # Set default gains
        if K_p is None:
            self.K_p = np.diag([1.0, 1.0, 1.0])
        elif np.isscalar(K_p):
            self.K_p = np.diag([K_p, K_p, K_p])
        else:
            self.K_p = np.array(K_p)
        
        if K_d is None:
            self.K_d = np.diag([2.0, 2.0, 2.0])
        elif np.isscalar(K_d):
            self.K_d = np.diag([K_d, K_d, K_d])
        else:
            self.K_d = np.array(K_d)
        
        self.use_feedforward = use_feedforward
        
        # Current tracking state
        self.time = 0.0
        self.position_error = np.zeros(3)
        self.velocity_error = np.zeros(3)
        self.attitude_error = np.zeros(3)
        
    def reset(self) -> None:
        """Reset trajectory tracker state."""
        self.time = 0.0
        self.position_error = np.zeros(3)
        self.velocity_error = np.zeros(3)
        self.attitude_error = np.zeros(3)
    
    def update(
        self,
        t: float,
        vehicle_position: np.ndarray,
        vehicle_velocity: np.ndarray,
        vehicle_attitude: np.ndarray,
        trajectory: "TrajectoryProtocol"
    ) -> Dict[str, Any]:
        """
        Update trajectory tracking errors for current vehicle state.
        
        Args:
            t: Current time (seconds)
            vehicle_position: Vehicle position [x, y, z] in world frame
            vehicle_velocity: Vehicle velocity [vx, vy, vz] in world frame
            vehicle_attitude: Vehicle attitude [roll, pitch, yaw]
            trajectory: Trajectory object with methods:
                - trajectory.position(t) -> np.ndarray
                - trajectory.velocity(t) -> np.ndarray
                - trajectory.acceleration(t) -> np.ndarray (if feedforward)
                - trajectory.attitude(t) -> np.ndarray
        
        Returns:
            Dictionary with tracking errors and desired commands
        """
        self.time = t
        
        # Get desired trajectory state at current time
        desired_position = trajectory.position(t)
        desired_velocity = trajectory.velocity(t)
        desired_attitude = trajectory.attitude(t)
        
        if self.use_feedforward:
            desired_acceleration = trajectory.acceleration(t)
        else:
            desired_acceleration = np.zeros(3)
        
        # Compute position error (world frame)
        self.position_error = vehicle_position - desired_position
        
        # Compute velocity error (world frame)
        self.velocity_error = vehicle_velocity - desired_velocity
        
        # Compute desired acceleration command (PD + feedforward)
        # a_cmd = a_d - K_p * e_p - K_d * e_v
        commanded_acceleration = (
            desired_acceleration 
            - self.K_p @ self.position_error 
            - self.K_d @ self.velocity_error
        )
        
        # Compute attitude errors
        self.attitude_error = np.array([
            geomutils.ssa(vehicle_attitude[0] - desired_attitude[0]),  # roll
            geomutils.ssa(vehicle_attitude[1] - desired_attitude[1]),  # pitch
            geomutils.ssa(vehicle_attitude[2] - desired_attitude[2]),  # yaw
        ])
        
        return {
            'time': t,
            'position_error': self.position_error.copy(),
            'velocity_error': self.velocity_error.copy(),
            'attitude_error': self.attitude_error.copy(),
            'desired_position': desired_position,
            'desired_velocity': desired_velocity,
            'desired_acceleration': desired_acceleration,
            'commanded_acceleration': commanded_acceleration,
            'desired_attitude': desired_attitude,
        }
    
    def get_normalized_errors(
        self,
        max_position_error: float = 20.0,
        max_velocity_error: float = 5.0
    ) -> dict:
        """
        Get normalized tracking errors for RL observation.
        
        Args:
            max_position_error: Maximum expected position error for normalization
            max_velocity_error: Maximum expected velocity error for normalization
        
        Returns:
            Dictionary with normalized errors in [-1, 1]
        """
        return {
            'position_error_norm': np.clip(
                self.position_error / max_position_error, -1, 1
            ),
            'velocity_error_norm': np.clip(
                self.velocity_error / max_velocity_error, -1, 1
            ),
            'attitude_error_norm': np.clip(
                self.attitude_error / np.pi, -1, 1
            ),
        }
    
    def get_tracking_metrics(self) -> dict:
        """
        Get tracking performance metrics.
        
        Returns:
            Dictionary with tracking metrics
        """
        return {
            'position_error_norm': np.linalg.norm(self.position_error),
            'velocity_error_norm': np.linalg.norm(self.velocity_error),
            'attitude_error_norm': np.linalg.norm(self.attitude_error),
            'position_error_max': np.max(np.abs(self.position_error)),
            'velocity_error_max': np.max(np.abs(self.velocity_error)),
            'attitude_error_max': np.max(np.abs(self.attitude_error)),
        }


class Trajectory:
    """
    Time-parameterized trajectory for tracking.
    
    A trajectory defines desired position, velocity, and acceleration
    as functions of time: p_d(t), v_d(t), a_d(t).
    
    This is different from a Path which is parameterized by arc length s.
    """
    
    def __init__(
        self,
        waypoints: np.ndarray,
        timing: np.ndarray,
        interpolation_method: str = 'cubic'
    ):
        """
        Initialize trajectory from waypoints and timing.
        
        Args:
            waypoints: Nx3 array of waypoints [[x0,y0,z0], [x1,y1,z1], ...]
            timing: N array of time stamps [t0, t1, t2, ...]
            interpolation_method: 'linear', 'cubic', or 'quintic'
        """
        self.waypoints = np.array(waypoints)
        self.timing = np.array(timing)
        self.interpolation_method = interpolation_method
        
        if len(self.waypoints) != len(self.timing):
            raise ValueError("Number of waypoints must match number of time stamps")
        
        if len(self.waypoints) < 2:
            raise ValueError("At least 2 waypoints required")
        
        if not np.all(np.diff(self.timing) > 0):
            raise ValueError("Time stamps must be strictly increasing")
        
        # Create time-parameterized trajectory
        self._create_trajectory()
    
    def _create_trajectory(self):
        """Create smooth time-parameterized trajectory using interpolation."""
        from scipy.interpolate import CubicSpline, interp1d
        
        if self.interpolation_method == 'cubic':
            # Cubic spline interpolation (C2 continuous)
            self.x_spline = CubicSpline(self.timing, self.waypoints[:, 0])
            self.y_spline = CubicSpline(self.timing, self.waypoints[:, 1])
            self.z_spline = CubicSpline(self.timing, self.waypoints[:, 2])
        
        elif self.interpolation_method == 'linear':
            # Linear interpolation (C0 continuous)
            self.x_spline = interp1d(self.timing, self.waypoints[:, 0], kind='linear')
            self.y_spline = interp1d(self.timing, self.waypoints[:, 1], kind='linear')
            self.z_spline = interp1d(self.timing, self.waypoints[:, 2], kind='linear')
        
        else:
            raise ValueError(f"Unknown interpolation method: {self.interpolation_method}")
    
    def position(self, t: float) -> np.ndarray:
        """
        Get desired position at time t.
        
        Args:
            t: Time (seconds)
        
        Returns:
            3D position [x, y, z]
        """
        # Clamp time to trajectory duration
        t = np.clip(t, self.timing[0], self.timing[-1])
        
        return np.array([
            self.x_spline(t),
            self.y_spline(t),
            self.z_spline(t),
        ])
    
    def velocity(self, t: float) -> np.ndarray:
        """
        Get desired velocity at time t (first derivative).
        
        Args:
            t: Time (seconds)
        
        Returns:
            3D velocity [vx, vy, vz]
        """
        t = np.clip(t, self.timing[0], self.timing[-1])
        
        if self.interpolation_method == 'cubic':
            return np.array([
                self.x_spline.derivative()(t),
                self.y_spline.derivative()(t),
                self.z_spline.derivative()(t),
            ])
        elif self.interpolation_method == 'linear':
            # For linear interpolation, compute finite difference
            dt = 1e-4
            t_next = min(t + dt, self.timing[-1])
            p1 = self.position(t)
            p2 = self.position(t_next)
            return (p2 - p1) / (t_next - t)
        else:
            return np.zeros(3)
    
    def acceleration(self, t: float) -> np.ndarray:
        """
        Get desired acceleration at time t (second derivative).
        
        Args:
            t: Time (seconds)
        
        Returns:
            3D acceleration [ax, ay, az]
        """
        t = np.clip(t, self.timing[0], self.timing[-1])
        
        if self.interpolation_method == 'cubic':
            return np.array([
                self.x_spline.derivative(2)(t),
                self.y_spline.derivative(2)(t),
                self.z_spline.derivative(2)(t),
            ])
        else:
            # For non-cubic methods, return zero acceleration
            return np.zeros(3)
    
    def attitude(self, t: float) -> np.ndarray:
        """
        Get desired attitude at time t (derived from velocity vector).
        
        Args:
            t: Time (seconds)
        
        Returns:
            Attitude [roll, pitch, yaw] in radians
        """
        v = self.velocity(t)
        v_norm = np.linalg.norm(v)
        
        if v_norm < 1e-6:
            # No velocity, return zero attitude
            return np.array([0.0, 0.0, 0.0])
        
        # Desired yaw (heading) from horizontal velocity
        yaw = np.arctan2(v[1], v[0])
        
        # Desired pitch from velocity vector
        pitch = np.arctan2(-v[2], np.sqrt(v[0]**2 + v[1]**2))
        
        # Roll is typically zero for AUV
        roll = 0.0
        
        return np.array([roll, pitch, yaw])
    
    @property
    def duration(self) -> float:
        """Get total trajectory duration."""
        return self.timing[-1] - self.timing[0]
    
    @property
    def start_time(self) -> float:
        """Get trajectory start time."""
        return self.timing[0]
    
    @property
    def end_time(self) -> float:
        """Get trajectory end time."""
        return self.timing[-1]
    
    def is_complete(self, t: float) -> bool:
        """Check if trajectory is complete at time t."""
        return t >= self.timing[-1]


def create_trajectory_from_path(
    path: any,
    velocity_profile: np.ndarray,
    start_time: float = 0.0
) -> Trajectory:
    """
    Create a time-parameterized trajectory from a spatial path and velocity profile.
    
    Args:
        path: Path object with waypoints
        velocity_profile: Desired velocity at each waypoint [v0, v1, v2, ...]
        start_time: Start time of trajectory
    
    Returns:
        Trajectory object
    """
    waypoints = path.waypoints
    n_waypoints = len(waypoints)
    
    if len(velocity_profile) != n_waypoints:
        raise ValueError("Velocity profile length must match number of waypoints")
    
    # Compute time stamps based on distances and velocities
    timing = [start_time]
    for i in range(1, n_waypoints):
        distance = np.linalg.norm(waypoints[i] - waypoints[i-1])
        avg_velocity = (velocity_profile[i] + velocity_profile[i-1]) / 2.0
        
        if avg_velocity < 1e-6:
            raise ValueError("Velocity must be positive")
        
        dt = distance / avg_velocity
        timing.append(timing[-1] + dt)
    
    timing = np.array(timing)
    
    return Trajectory(waypoints, timing)


def create_constant_velocity_trajectory(
    waypoints: np.ndarray,
    velocity: float,
    start_time: float = 0.0
) -> Trajectory:
    """
    Create a trajectory with constant velocity.
    
    Args:
        waypoints: Nx3 array of waypoints
        velocity: Constant desired velocity (m/s)
        start_time: Start time of trajectory
    
    Returns:
        Trajectory object
    """
    n_waypoints = len(waypoints)
    velocity_profile = np.full(n_waypoints, velocity)
    
    # Create a simple path object
    class SimplePath:
        def __init__(self, waypoints):
            self.waypoints = waypoints
    
    path = SimplePath(waypoints)
    
    return create_trajectory_from_path(path, velocity_profile, start_time)


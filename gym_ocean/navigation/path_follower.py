"""
Path following module.

Computes path following errors and guidance commands using lookahead guidance law.

This implementation is refactored from the original PathColav3d.update_control_errors()
method and provides the same functionality with improved modularity:

Original implementation:
- SF_rotation = geom.Rzyx(0, upsilon_p, chi_p)
- epsilon = SF_rotation.T @ (vessel.position - path(prog))
- e = epsilon[1], h = epsilon[2]  # Cross-track and altitude errors
- chi_r = arctan2(-e, la_dist)     # Heading correction
- upsilon_r = arctan2(h, sqrt(e^2 + la_dist^2))  # Pitch correction
- chi_d = chi_p + chi_r, upsilon_d = upsilon_p + upsilon_r
- chi_error = vessel.chi - chi_d   # Error relative to desired heading

New implementation:
- Provides the same calculations in a modular, testable structure
- Uses geomutils functions directly for consistency
- Matches original behavior exactly
"""

from typing import Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np

from ..utils import geomutils

if TYPE_CHECKING:
    from ..core.protocols import PathProtocol


class PathFollower:
    """
    Path following module using lookahead guidance with cruise speed control.
    
    Computes:
    - Cross-track error
    - Along-track error (progress)
    - Heading error
    - Pitch error
    - Speed error (cruise control)
    - Desired guidance commands
    
    This implementation matches the original PathColav3d design with:
    - LOS (Line-of-Sight) guidance for path following
    - Constant cruise speed control
    """
    
    def __init__(
        self, 
        lookahead_distance: float = 10.0, 
        cruise_speed: float = 1.5,
        enable_speed_control: bool = True
    ):
        """
        Initialize path following module.
        
        Args:
            lookahead_distance: Lookahead distance for guidance law (meters)
            cruise_speed: Desired cruise speed (m/s), default 1.5 m/s
            enable_speed_control: Whether to enable cruise speed control (default True)
                If False, operates as pure path following without speed constraints
        """
        self.lookahead_distance = lookahead_distance
        self.cruise_speed = cruise_speed
        self.enable_speed_control = enable_speed_control
        
        # Current tracking state
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        self.speed_error = 0.0
        
    def reset(self) -> None:
        """Reset path following module state."""
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        self.speed_error = 0.0
    
    def update(
        self,
        vehicle_position: np.ndarray,
        vehicle_velocity: Optional[np.ndarray],
        vehicle_attitude: np.ndarray,
        path: "PathProtocol",
        progress: float
    ) -> Dict[str, float]:
        """
        Update path following errors for current vehicle state.
        
        Args:
            vehicle_position: Vehicle position [x, y, z]
            vehicle_velocity: Vehicle velocity [u, v, w] in body frame
                Required if enable_speed_control=True, can be None otherwise
            vehicle_attitude: Vehicle attitude [roll, pitch, yaw]
            path: Path object with methods get_direction_angles, get_closest_u
            progress: Current progress along path
            
        Returns:
            Dictionary with path following errors and guidance commands
        """
        self.progress = progress
        
        # Get path state at current progress
        path_position = path(progress)
        chi_path, upsilon_path = path.get_direction_angles(progress)
        
        # Compute cross-track and altitude errors in path frame
        cross_track_error, altitude_error = self._compute_position_errors(
            vehicle_position,
            path_position,
            chi_path,
            upsilon_path
        )
        
        # Store position errors
        self.cross_track_error = cross_track_error
        self.altitude_error = altitude_error
        
        # Compute speed error (cruise control) if enabled
        if self.enable_speed_control:
            if vehicle_velocity is None:
                raise ValueError("vehicle_velocity is required when enable_speed_control=True")
            # Matches original: u_error = (cruise_speed - vessel.relative_velocity[0]) / 2
            current_forward_speed = vehicle_velocity[0]  # u component (surge)
            self.speed_error = np.clip((self.cruise_speed - current_forward_speed) / 2.0, -1, 1)
        else:
            self.speed_error = 0.0
        
        # Compute desired guidance commands based on position errors
        desired_heading, desired_pitch = self._compute_guidance(
            chi_path,
            upsilon_path,
            cross_track_error,
            altitude_error
        )
        
        # Compute heading and pitch errors relative to desired commands
        # This matches the original implementation where errors are computed
        # relative to the desired (path + correction) angles
        vehicle_yaw = vehicle_attitude[2]
        vehicle_pitch = vehicle_attitude[1]
        
        self.heading_error = geomutils.ssa(vehicle_yaw - desired_heading)
        self.pitch_error = geomutils.ssa(vehicle_pitch - desired_pitch)
        
        # Build result dictionary
        result = {
            'cross_track_error': self.cross_track_error,
            'altitude_error': self.altitude_error,
            'heading_error': self.heading_error,
            'pitch_error': self.pitch_error,
            'desired_heading': desired_heading,
            'desired_pitch': desired_pitch,
            'path_heading': chi_path,
            'path_pitch': upsilon_path,
        }
        
        # Add speed control fields only if enabled
        if self.enable_speed_control:
            result['speed_error'] = self.speed_error
            result['cruise_speed'] = self.cruise_speed
        
        return result
    
    def _compute_position_errors(
        self,
        vehicle_position: np.ndarray,
        path_position: np.ndarray,
        path_heading: float,
        path_pitch: float
    ) -> Tuple[float, float]:
        """
        Compute position errors in path (Serret-Frenet) frame.
        
        This matches the original implementation:
        SF_rotation = geom.Rzyx(0, upsilon_p, chi_p)
        epsilon = SF_rotation.T @ (vehicle_position - path_position)
        e = epsilon[1]  # cross-track error
        h = epsilon[2]  # altitude error
        
        Args:
            vehicle_position: [x, y, z] in world frame
            path_position: [x, y, z] in world frame
            path_heading: Path heading angle (chi) in radians
            path_pitch: Path pitch angle (upsilon) in radians
            
        Returns:
            Tuple of (cross_track_error, altitude_error)
        """
        # Position error in world frame
        position_error = vehicle_position - path_position
        
        # Rotation matrix from world frame to path (Serret-Frenet) frame
        # Using geomutils.Rzyx(roll, pitch, yaw) with roll=0
        # This matches: SF_rotation = geom.Rzyx(0, upsilon_p, chi_p)
        R_path = geomutils.Rzyx(0, path_pitch, path_heading)
        
        # Transform error to path frame
        # epsilon[0] = along-track error (forward)
        # epsilon[1] = cross-track error (lateral)
        # epsilon[2] = altitude error (vertical)
        # This matches: epsilon = SF_rotation.T @ (vessel.position - path(prog))
        error_path_frame = R_path.T @ position_error
        
        cross_track_error = error_path_frame[1]  # Lateral error (e)
        altitude_error = error_path_frame[2]     # Vertical error (h)
        
        return cross_track_error, altitude_error
    
    def _compute_guidance(
        self,
        path_heading: float,
        path_pitch: float,
        cross_track_error: float,
        altitude_error: float
    ) -> Tuple[float, float]:
        """
        Compute desired heading and pitch using lookahead guidance.
        
        This implements the same proportional navigation law as the original:
        chi_r = arctan2(-e, la_dist)
        chi_d = chi_p + chi_r
        upsilon_r = arctan2(h, sqrt(e^2 + la_dist^2))
        upsilon_d = upsilon_p + upsilon_r
        
        Args:
            path_heading: Path heading (chi_p) in radians
            path_pitch: Path pitch (upsilon_p) in radians
            cross_track_error: Lateral error (e) in meters
            altitude_error: Vertical error (h) in meters
            
        Returns:
            Tuple of (desired_heading, desired_pitch) in radians
        · 
        Note:
            lookahead_distance corresponds to la_dist in original implementation
        """
        # Heading correction based on cross-track error
        # chi_r = arctan2(-e, la_dist)
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = path_heading + chi_correction  # chi_d = chi_p + chi_r
        
        # Pitch correction based on altitude error
        # upsilon_r = arctan2(h, sqrt(e^2 + la_dist^2))
        lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_distance)
        desired_pitch = path_pitch + upsilon_correction  # upsilon_d = upsilon_p + upsilon_r
        
        return desired_heading, desired_pitch
    
    def get_normalized_errors(self, max_cross_track: float = 20.0) -> Dict[str, float]:
        """
        Get normalized tracking errors for RL observation.
        
        Args:
            max_cross_track: Maximum expected cross-track error for normalization
            
        Returns:
            Dictionary with normalized errors in [-1, 1]
        """
        result = {
            'cross_track_error_norm': np.clip(self.cross_track_error / max_cross_track, -1, 1),
            'altitude_error_norm': np.clip(self.altitude_error / max_cross_track, -1, 1),
            'heading_error_norm': np.clip(self.heading_error / np.pi, -1, 1),
            'pitch_error_norm': np.clip(self.pitch_error / np.pi, -1, 1),
        }
        
        # Add speed error only if speed control is enabled
        if self.enable_speed_control:
            result['speed_error_norm'] = self.speed_error  # Already normalized in [-1, 1]
        
        return result


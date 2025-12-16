"""
Path following module.

Computes path following errors and guidance commands using lookahead guidance law.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ....utils import ssa, Rzyx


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
            enable_speed_control: Whether to enable cruise speed control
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
        path: Any,
        progress: float
    ) -> Dict[str, float]:
        """
        Update path following errors for current vehicle state.
        
        Args:
            vehicle_position: Vehicle position [x, y, z]
            vehicle_velocity: Vehicle velocity [u, v, w] in body frame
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
            current_forward_speed = vehicle_velocity[0]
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
        vehicle_yaw = vehicle_attitude[2]
        vehicle_pitch = vehicle_attitude[1]
        
        self.heading_error = ssa(vehicle_yaw - desired_heading)
        self.pitch_error = ssa(vehicle_pitch - desired_pitch)
        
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
        """Compute position errors in path (Serret-Frenet) frame."""
        position_error = vehicle_position - path_position
        R_path = Rzyx(0, path_pitch, path_heading)
        error_path_frame = R_path.T @ position_error
        
        cross_track_error = error_path_frame[1]
        altitude_error = error_path_frame[2]
        
        return cross_track_error, altitude_error
    
    def _compute_guidance(
        self,
        path_heading: float,
        path_pitch: float,
        cross_track_error: float,
        altitude_error: float
    ) -> Tuple[float, float]:
        """Compute desired heading and pitch using lookahead guidance."""
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = path_heading + chi_correction
        
        lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_distance)
        desired_pitch = path_pitch + upsilon_correction
        
        return desired_heading, desired_pitch
    
    def get_normalized_errors(self, max_cross_track: float = 20.0) -> Dict[str, float]:
        """Get normalized tracking errors for RL observation."""
        result = {
            'cross_track_error_norm': np.clip(self.cross_track_error / max_cross_track, -1, 1),
            'altitude_error_norm': np.clip(self.altitude_error / max_cross_track, -1, 1),
            'heading_error_norm': np.clip(self.heading_error / np.pi, -1, 1),
            'pitch_error_norm': np.clip(self.pitch_error / np.pi, -1, 1),
        }
        
        if self.enable_speed_control:
            result['speed_error_norm'] = self.speed_error
        
        return result

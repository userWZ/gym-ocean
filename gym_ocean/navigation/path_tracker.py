"""
Path tracking module.

Computes path following errors and guidance commands.
"""

from typing import Tuple

import numpy as np


class PathTracker:
    """
    Path tracking system using lookahead guidance.
    
    Computes:
    - Cross-track error
    - Along-track error (progress)
    - Heading error
    - Pitch error
    - Desired guidance commands
    """
    
    def __init__(self, lookahead_distance: float = 10.0):
        """
        Initialize path tracker.
        
        Args:
            lookahead_distance: Lookahead distance for guidance law (meters)
        """
        self.lookahead_distance = lookahead_distance
        
        # Current tracking state
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
        
    def reset(self) -> None:
        """Reset tracker state."""
        self.progress = 0.0
        self.cross_track_error = 0.0
        self.altitude_error = 0.0
        self.heading_error = 0.0
        self.pitch_error = 0.0
    
    def update(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        path: any,  # Path3D object
        progress: float
    ) -> dict:
        """
        Update tracking errors for current vehicle state.
        
        Args:
            vehicle_position: Vehicle position [x, y, z]
            vehicle_attitude: Vehicle attitude [roll, pitch, yaw]
            path: Path object with methods get_direction_angles, get_closest_u
            progress: Current progress along path
            
        Returns:
            Dictionary with tracking errors and guidance commands
        """
        self.progress = progress
        
        # Get path state at current progress
        path_position = path(progress)
        chi_path, upsilon_path = path.get_direction_angles(progress)
        
        # Compute path-following errors
        errors = self._compute_errors(
            vehicle_position,
            vehicle_attitude,
            path_position,
            chi_path,
            upsilon_path
        )
        
        # Store errors
        self.cross_track_error = errors['cross_track_error']
        self.altitude_error = errors['altitude_error']
        self.heading_error = errors['heading_error']
        self.pitch_error = errors['pitch_error']
        
        # Compute guidance commands
        desired_heading, desired_pitch = self._compute_guidance(
            chi_path,
            upsilon_path,
            self.cross_track_error,
            self.altitude_error
        )
        
        return {
            'cross_track_error': self.cross_track_error,
            'altitude_error': self.altitude_error,
            'heading_error': self.heading_error,
            'pitch_error': self.pitch_error,
            'desired_heading': desired_heading,
            'desired_pitch': desired_pitch,
            'path_heading': chi_path,
            'path_pitch': upsilon_path,
        }
    
    def _compute_errors(
        self,
        vehicle_position: np.ndarray,
        vehicle_attitude: np.ndarray,
        path_position: np.ndarray,
        path_heading: float,
        path_pitch: float
    ) -> dict:
        """
        Compute tracking errors.
        
        Args:
            vehicle_position: [x, y, z]
            vehicle_attitude: [roll, pitch, yaw]
            path_position: [x, y, z]
            path_heading: Path heading angle (chi)
            path_pitch: Path pitch angle (upsilon)
            
        Returns:
            Dictionary with error components
        """
        # Position error in world frame
        position_error = vehicle_position - path_position
        
        # Rotation matrix from path frame to world frame
        R_path = self._rotation_matrix_zyx(path_heading, path_pitch)
        
        # Error in path frame (Serret-Frenet frame)
        error_path_frame = R_path.T @ position_error
        
        cross_track_error = error_path_frame[1]  # Lateral error
        altitude_error = error_path_frame[2]     # Vertical error
        
        # Heading and pitch errors
        vehicle_yaw = vehicle_attitude[2]
        vehicle_pitch = vehicle_attitude[1]
        
        heading_error = self._smallest_angle(vehicle_yaw - path_heading)
        pitch_error = self._smallest_angle(vehicle_pitch - path_pitch)
        
        return {
            'cross_track_error': cross_track_error,
            'altitude_error': altitude_error,
            'heading_error': heading_error,
            'pitch_error': pitch_error,
        }
    
    def _compute_guidance(
        self,
        path_heading: float,
        path_pitch: float,
        cross_track_error: float,
        altitude_error: float
    ) -> Tuple[float, float]:
        """
        Compute desired heading and pitch using lookahead guidance.
        
        Uses a simple proportional navigation law.
        
        Args:
            path_heading: Path heading (chi)
            path_pitch: Path pitch (upsilon)
            cross_track_error: Lateral error
            altitude_error: Vertical error
            
        Returns:
            Tuple of (desired_heading, desired_pitch)
        """
        # Heading correction based on cross-track error
        chi_correction = np.arctan2(-cross_track_error, self.lookahead_distance)
        desired_heading = path_heading + chi_correction
        
        # Pitch correction based on altitude error
        lateral_distance = np.sqrt(cross_track_error**2 + self.lookahead_distance**2)
        upsilon_correction = np.arctan2(altitude_error, lateral_distance)
        desired_pitch = path_pitch + upsilon_correction
        
        return desired_heading, desired_pitch
    
    @staticmethod
    def _rotation_matrix_zyx(yaw: float, pitch: float) -> np.ndarray:
        """
        Create simplified rotation matrix for path frame.
        
        Args:
            yaw: Yaw angle
            pitch: Pitch angle
            
        Returns:
            3x3 rotation matrix
        """
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        
        R = np.array([
            [cy*cp, cy*sp, sy],
            [-sy*cp, -sy*sp, cy],
            [-sp, cp, 0]
        ])
        
        return R
    
    @staticmethod
    def _smallest_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (angle + np.pi) % (2 * np.pi) - np.pi
    
    def get_normalized_errors(self, max_cross_track: float = 20.0) -> dict:
        """
        Get normalized tracking errors for RL observation.
        
        Args:
            max_cross_track: Maximum expected cross-track error for normalization
            
        Returns:
            Dictionary with normalized errors in [-1, 1]
        """
        return {
            'cross_track_error_norm': np.clip(self.cross_track_error / max_cross_track, -1, 1),
            'altitude_error_norm': np.clip(self.altitude_error / max_cross_track, -1, 1),
            'heading_error_norm': np.clip(self.heading_error / np.pi, -1, 1),
            'pitch_error_norm': np.clip(self.pitch_error / np.pi, -1, 1),
        }


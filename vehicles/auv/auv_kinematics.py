"""
AUV kinematics module.

Handles coordinate transformations and kinematic relationships.
"""

from typing import Tuple

import numpy as np


class AUVKinematics:
    """
    Kinematic transformations for AUV.
    
    Handles conversions between:
    - Body frame and world frame (NED coordinates)
    - Euler angles and rotation matrices
    - Linear and angular velocities
    """
    
    @staticmethod
    def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
        """
        Convert Euler angles to rotation matrix (ZYX convention).
        
        Args:
            roll: Roll angle (rad)
            pitch: Pitch angle (rad)
            yaw: Yaw angle (rad)
            
        Returns:
            3x3 rotation matrix from body to NED frame
        """
        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        
        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp,   cp*sr,            cp*cr]
        ])
        
        return R
    
    @staticmethod
    def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert rotation matrix to Euler angles (ZYX convention).
        
        Args:
            R: 3x3 rotation matrix
            
        Returns:
            Tuple of (roll, pitch, yaw) in radians
        """
        pitch = np.arcsin(-R[2, 0])
        
        # Check for gimbal lock
        if np.abs(np.cos(pitch)) > 1e-6:
            roll = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(R[1, 0], R[0, 0])
        else:
            # Gimbal lock case
            roll = 0.0
            yaw = np.arctan2(-R[0, 1], R[1, 1])
        
        return roll, pitch, yaw
    
    @staticmethod
    def body_to_world_velocity(
        body_velocity: np.ndarray,
        roll: float,
        pitch: float,
        yaw: float
    ) -> np.ndarray:
        """
        Transform velocity from body frame to world frame.
        
        Args:
            body_velocity: 3D velocity in body frame
            roll: Roll angle (rad)
            pitch: Pitch angle (rad)
            yaw: Yaw angle (rad)
            
        Returns:
            3D velocity in world frame
        """
        R = AUVKinematics.euler_to_rotation_matrix(roll, pitch, yaw)
        return R @ body_velocity
    
    @staticmethod
    def world_to_body_velocity(
        world_velocity: np.ndarray,
        roll: float,
        pitch: float,
        yaw: float
    ) -> np.ndarray:
        """
        Transform velocity from world frame to body frame.
        
        Args:
            world_velocity: 3D velocity in world frame
            roll: Roll angle (rad)
            pitch: Pitch angle (rad)
            yaw: Yaw angle (rad)
            
        Returns:
            3D velocity in body frame
        """
        R = AUVKinematics.euler_to_rotation_matrix(roll, pitch, yaw)
        return R.T @ world_velocity
    
    @staticmethod
    def angular_velocity_to_euler_rates(
        angular_velocity: np.ndarray,
        roll: float,
        pitch: float
    ) -> np.ndarray:
        """
        Convert angular velocity to Euler angle rates.
        
        Args:
            angular_velocity: [p, q, r] in body frame (rad/s)
            roll: Current roll angle (rad)
            pitch: Current pitch angle (rad)
            
        Returns:
            Euler angle rates [roll_dot, pitch_dot, yaw_dot] (rad/s)
        """
        p, q, r = angular_velocity
        
        sr = np.sin(roll)
        cr = np.cos(roll)
        cp = np.cos(pitch)
        tp = np.tan(pitch)
        
        # Transformation matrix
        euler_rates = np.array([
            p + sr*tp*q + cr*tp*r,
            cr*q - sr*r,
            (sr/cp)*q + (cr/cp)*r
        ])
        
        return euler_rates
    
    @staticmethod
    def compute_course_angle(velocity: np.ndarray) -> float:
        """
        Compute course angle (chi) from velocity vector.
        
        Args:
            velocity: 3D velocity vector in world frame
            
        Returns:
            Course angle in radians
        """
        return np.arctan2(velocity[1], velocity[0])
    
    @staticmethod
    def compute_path_angle(velocity: np.ndarray) -> float:
        """
        Compute path angle (gamma/upsilon) from velocity vector.
        
        Args:
            velocity: 3D velocity vector in world frame
            
        Returns:
            Path angle in radians (positive is down for NED)
        """
        horizontal_speed = np.sqrt(velocity[0]**2 + velocity[1]**2)
        return np.arctan2(velocity[2], horizontal_speed)
    
    @staticmethod
    def smallest_signed_angle(angle: float) -> float:
        """
        Wrap angle to [-pi, pi].
        
        Args:
            angle: Angle in radians
            
        Returns:
            Wrapped angle in [-pi, pi]
        """
        return (angle + np.pi) % (2 * np.pi) - np.pi


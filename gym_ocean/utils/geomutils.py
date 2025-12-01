#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
几何工具模块 (Geometry Utilities Module)

该模块提供了AUV（自主水下航行器）系统中使用的几何变换和数学工具函数。
主要功能包括角度标准化、旋转矩阵、雅可比矩阵、反对称矩阵等核心几何运算。

主要功能:
    - 角度标准化 (ssa): 将角度标准化到 [-π, π] 范围
    - 旋转矩阵 (Rzyx): ZYX欧拉角到旋转矩阵的转换
    - 变换矩阵 (Tzyx): ZYX欧拉角到角速度变换矩阵  
    - 雅可比矩阵 (J): 从体坐标系到惯性坐标系的变换矩阵
    - 反对称矩阵 (S_skew): 向量的反对称矩阵表示
    - 坐标变换 (move_to_CO): 从重心到原点的矩阵变换

作者: AUV项目组
创建时间: 2023
最后修改: 2024
版本: 1.0
"""

import numpy as np


def ssa(angle):
    return ((angle + np.pi) % (2*np.pi)) - np.pi


def Rzyx(phi, theta, psi):
    cphi = np.cos(phi)
    sphi = np.sin(phi)
    cth = np.cos(theta)
    sth = np.sin(theta)
    cpsi = np.cos(psi)
    spsi = np.sin(psi)

    return np.vstack([
        np.hstack([cpsi*cth, -spsi*cphi+cpsi*sth*sphi, spsi*sphi+cpsi*cphi*sth]),
        np.hstack([spsi*cth, cpsi*cphi+sphi*sth*spsi, -cpsi*sphi+sth*spsi*cphi]),
        np.hstack([-sth, cth*sphi, cth*cphi])])


def Tzyx(phi, theta, psi):
    sphi = np.sin(phi)
    tth = np.tan(theta)
    cphi = np.cos(phi)
    cth = np.cos(theta)

    return np.vstack([
        np.hstack([1, sphi*tth, cphi*tth]), 
        np.hstack([0, cphi, -sphi]),
        np.hstack([0, sphi/cth, cphi/cth])])


def J(eta):
    phi = eta[3]
    theta = eta[4]
    psi = eta[5]

    R = Rzyx(phi, theta, psi)
    T = Tzyx(phi, theta, psi)
    zero = np.zeros((3,3))

    return np.vstack([
        np.hstack([R, zero]),
        np.hstack([zero, T])])


def S_skew(a):
    a1 = a[0]
    a2 = a[1]
    a3 = a[2]

    return np.vstack([
        np.hstack([0, -a3, a2]),
        np.hstack([a3, 0, -a1]),
        np.hstack([-a2, a1, 0])])


def _H(r):
    I3 = np.identity(3)
    zero = np.zeros((3,3))

    return np.vstack([
        np.hstack([I3, np.transpose(S_skew(r))]),
        np.hstack([zero, I3])])


def move_to_CO(A_CG, r_g):
    H = _H(r_g)
    Ht = np.transpose(H)
    A_CO = Ht.dot(A_CG).dot(H)
    return A_CO


# ============================================================================
# Additional kinematics functions (merged from AUVKinematics)
# ============================================================================

def rotation_matrix_to_euler(R):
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


def body_to_world_velocity(body_velocity, roll, pitch, yaw):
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
    R = Rzyx(roll, pitch, yaw)
    return R @ body_velocity


def world_to_body_velocity(world_velocity, roll, pitch, yaw):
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
    R = Rzyx(roll, pitch, yaw)
    return R.T @ world_velocity


def angular_velocity_to_euler_rates(angular_velocity, roll, pitch):
    """
    Convert angular velocity to Euler angle rates.
    
    This is the same as using Tzyx matrix, but provides a more descriptive interface.
    
    Args:
        angular_velocity: [p, q, r] in body frame (rad/s)
        roll: Current roll angle (rad)
        pitch: Current pitch angle (rad)
        
    Returns:
        Euler angle rates [roll_dot, pitch_dot, yaw_dot] (rad/s)
    """
    p, q, r = angular_velocity
    
    sphi = np.sin(roll)
    cphi = np.cos(roll)
    tth = np.tan(pitch)
    cth = np.cos(pitch)
    
    # Transformation matrix (same as Tzyx)
    euler_rates = np.array([
        p + sphi*tth*q + cphi*tth*r,
        cphi*q - sphi*r,
        (sphi/cth)*q + (cphi/cth)*r
    ])
    
    return euler_rates


def compute_course_angle(velocity):
    """
    Compute course angle (chi) from velocity vector.
    
    Args:
        velocity: 3D velocity vector in world frame
        
    Returns:
        Course angle in radians
    """
    return np.arctan2(velocity[1], velocity[0])


def compute_path_angle(velocity):
    """
    Compute path angle (gamma/upsilon) from velocity vector.
    
    Args:
        velocity: 3D velocity vector in world frame
        
    Returns:
        Path angle in radians (positive is down for NED)
    """
    horizontal_speed = np.sqrt(velocity[0]**2 + velocity[1]**2)
    return np.arctan2(velocity[2], horizontal_speed)

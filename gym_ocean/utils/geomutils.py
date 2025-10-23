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

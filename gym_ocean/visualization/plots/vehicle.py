"""
AUV 模型绘制模块。

从 matplotlib_renderer.py 拆分，提供逼真的 AUV 3D 模型绘制。
包含几何缓存机制，避免每帧重新生成顶点。
"""

from typing import Optional

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ..utils import create_rotation_matrix, AUV_BODY_COLOR, AUV_FIN_COLOR, AUV_PROP_COLOR


# =============================================================================
# 模块级几何缓存（预计算单位 AUV 几何体，仅需旋转+平移）
# =============================================================================

_CACHED_GEOMETRY = None
_N_THETA = 16


def _build_unit_geometry(scale: float = 5.0):
    """
    预计算单位 AUV 几何体顶点（以原点为中心）。

    Returns:
        字典，包含 nose_sections, body_sections, tail_sections,
        vertical_fins, horizontal_fins, propeller 的局部坐标。
    """
    length = 3.0 * scale
    body_radius = 0.2 * scale
    nose_len = 0.8 * scale
    tail_len = 1.0 * scale

    theta = np.linspace(0, 2 * np.pi, _N_THETA)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    geometry = {}

    # ====================== 头锥 ======================
    nose_x = np.linspace(length / 2, length / 2 - nose_len, 8)
    nose_r = body_radius * (length / 2 - nose_x) / nose_len
    nose_r[0] = 0.01 * scale

    nose_sections = []
    for i in range(len(nose_x) - 1):
        x1, x2 = nose_x[i], nose_x[i + 1]
        r1, r2 = nose_r[i], nose_r[i + 1]
        quads = []
        for j in range(_N_THETA):
            j_next = (j + 1) % _N_THETA
            quads.append(np.array([
                [x1, r1 * cos_t[j], r1 * sin_t[j]],
                [x1, r1 * cos_t[j_next], r1 * sin_t[j_next]],
                [x2, r2 * cos_t[j_next], r2 * sin_t[j_next]],
                [x2, r2 * cos_t[j], r2 * sin_t[j]],
            ]))
        nose_sections.append(quads)
    geometry['nose_sections'] = nose_sections

    # ====================== 圆柱体主体 ======================
    body_start = length / 2 - nose_len
    body_end = -length / 2 + tail_len
    body_x = np.linspace(body_start, body_end, 10)

    body_sections = []
    for i in range(len(body_x) - 1):
        x1, x2 = body_x[i], body_x[i + 1]
        quads = []
        for j in range(_N_THETA):
            j_next = (j + 1) % _N_THETA
            quads.append(np.array([
                [x1, body_radius * cos_t[j], body_radius * sin_t[j]],
                [x1, body_radius * cos_t[j_next], body_radius * sin_t[j_next]],
                [x2, body_radius * cos_t[j_next], body_radius * sin_t[j_next]],
                [x2, body_radius * cos_t[j], body_radius * sin_t[j]],
            ]))
        body_sections.append(quads)
    geometry['body_sections'] = body_sections

    # ====================== 尾锥 ======================
    tail_x = np.linspace(body_end, -length / 2, 8)
    tail_r = body_radius * (tail_x - (-length / 2)) / tail_len
    tail_r[-1] = 0.15 * scale

    tail_sections = []
    for i in range(len(tail_x) - 1):
        x1, x2 = tail_x[i], tail_x[i + 1]
        r1, r2 = tail_r[i], tail_r[i + 1]
        quads = []
        for j in range(_N_THETA):
            j_next = (j + 1) % _N_THETA
            quads.append(np.array([
                [x1, r1 * cos_t[j], r1 * sin_t[j]],
                [x1, r1 * cos_t[j_next], r1 * sin_t[j_next]],
                [x2, r2 * cos_t[j_next], r2 * sin_t[j_next]],
                [x2, r2 * cos_t[j], r2 * sin_t[j]],
            ]))
        tail_sections.append(quads)
    geometry['tail_sections'] = tail_sections

    # ====================== 十字形尾翼 ======================
    fin_height = 0.3 * scale
    fin_length = 0.2 * scale
    fin_start_x = body_end + 0.1
    fin_end_x = fin_start_x - fin_length

    # 垂直尾翼（上下）
    vertical_fins = []
    for z_sign in [1, -1]:
        verts = np.array([
            [fin_start_x, 0, z_sign * body_radius * 0.8],
            [fin_end_x, 0, z_sign * body_radius * 0.6],
            [fin_end_x, 0, z_sign * (body_radius * 0.6 + fin_height * 0.8)],
            [fin_start_x, 0, z_sign * (body_radius * 0.8 + fin_height)],
        ])
        vertical_fins.append(verts)
    geometry['vertical_fins'] = vertical_fins

    # 水平尾翼（左右）
    horizontal_fins = []
    for y_sign in [1, -1]:
        verts = np.array([
            [fin_start_x, y_sign * body_radius * 0.8, 0],
            [fin_end_x, y_sign * body_radius * 0.6, 0],
            [fin_end_x, y_sign * (body_radius * 0.6 + fin_height * 0.8), 0],
            [fin_start_x, y_sign * (body_radius * 0.8 + fin_height), 0],
        ])
        horizontal_fins.append(verts)
    geometry['horizontal_fins'] = horizontal_fins

    # ====================== 推进器 ======================
    prop_x = -length / 2 - 0.1
    prop_r = 0.15
    prop_len = 0.2
    prop_theta = np.linspace(0, 2 * np.pi, 12)

    propeller = []
    for j in range(len(prop_theta) - 1):
        verts = np.array([
            [prop_x, prop_r * np.cos(prop_theta[j]), prop_r * np.sin(prop_theta[j])],
            [prop_x, prop_r * np.cos(prop_theta[j + 1]), prop_r * np.sin(prop_theta[j + 1])],
            [prop_x - prop_len, prop_r * np.cos(prop_theta[j + 1]),
             prop_r * np.sin(prop_theta[j + 1])],
            [prop_x - prop_len, prop_r * np.cos(prop_theta[j]),
             prop_r * np.sin(prop_theta[j])],
        ])
        propeller.append(verts)
    geometry['propeller'] = propeller

    return geometry


def _get_geometry(scale: float = 5.0):
    """获取缓存的 AUV 几何体（惰性初始化）。"""
    global _CACHED_GEOMETRY
    if _CACHED_GEOMETRY is None:
        _CACHED_GEOMETRY = _build_unit_geometry(scale)
    return _CACHED_GEOMETRY


def draw_auv_model(
    ax,
    vehicle,
    color: str = AUV_BODY_COLOR,
    scale: float = 5.0,
) -> None:
    """
    绘制逼真的 AUV 形状。

    包括：流线型主体（头锥+圆柱+尾锥）、十字形尾翼、推进器。
    使用几何缓存，仅在首次调用时生成顶点，后续仅做旋转+平移变换。

    Args:
        ax: Matplotlib 3D 坐标轴
        vehicle: 载具对象（需有 position 和 attitude 属性）
        color: AUV 主体颜色
        scale: 缩放因子
    """
    pos = vehicle.position
    attitude = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)

    roll = attitude[0] if len(attitude) > 0 else 0
    pitch = attitude[1] if len(attitude) > 1 else 0
    yaw = attitude[2] if len(attitude) > 2 else 0

    R = create_rotation_matrix(roll, pitch, yaw)

    def transform_points(points):
        """将局部坐标变换到世界坐标。"""
        return (R @ np.asarray(points).T).T + pos

    geom = _get_geometry(scale)

    # 1. 头锥
    for quads in geom['nose_sections']:
        verts = [transform_points(q) for q in quads]
        pc = Poly3DCollection(verts, alpha=1.0, facecolor=color,
                              edgecolor='none', linewidth=0, zorder=100)
        ax.add_collection3d(pc)

    # 2. 圆柱体主体
    for quads in geom['body_sections']:
        verts = [transform_points(q) for q in quads]
        pc = Poly3DCollection(verts, alpha=1.0, facecolor=color,
                              edgecolor='none', linewidth=0, zorder=100)
        ax.add_collection3d(pc)

    # 3. 尾锥
    for quads in geom['tail_sections']:
        verts = [transform_points(q) for q in quads]
        pc = Poly3DCollection(verts, alpha=1.0, facecolor=color,
                              edgecolor='none', linewidth=0, zorder=100)
        ax.add_collection3d(pc)

    # 4. 垂直尾翼
    for fin_verts in geom['vertical_fins']:
        verts = transform_points(fin_verts)
        pc = Poly3DCollection([verts], alpha=1.0, facecolor=AUV_FIN_COLOR,
                              edgecolor='#1a1a1a', linewidth=0.5, zorder=100)
        ax.add_collection3d(pc)

    # 5. 水平尾翼
    for fin_verts in geom['horizontal_fins']:
        verts = transform_points(fin_verts)
        pc = Poly3DCollection([verts], alpha=1.0, facecolor=AUV_FIN_COLOR,
                              edgecolor='#1a1a1a', linewidth=0.5, zorder=100)
        ax.add_collection3d(pc)

    # 6. 推进器
    for prop_verts in geom['propeller']:
        verts = transform_points(prop_verts)
        pc = Poly3DCollection([verts], alpha=1.0, facecolor=AUV_PROP_COLOR,
                              edgecolor='none', linewidth=0, zorder=100)
        ax.add_collection3d(pc)

    # 中心点标记
    ax.scatter(*pos, c='white', s=50, marker='o', zorder=101,
              edgecolors='black', linewidths=0.5, label='AUV')

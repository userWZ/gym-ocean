"""
可视化公共工具模块。

提供可视化模块共享的工具函数和常量：
- resolve_bounds: 统一边界解析逻辑
- DEFAULT_COLORS: 颜色常量字典
- OBSTACLE_PATTERN_COLORS: 障碍物运动模式颜色
- create_rotation_matrix: ZYX 欧拉角旋转矩阵
"""

from typing import Dict, Tuple
import numpy as np


# =============================================================================
# 颜色常量
# =============================================================================

DEFAULT_COLORS: Dict[str, str] = {
    'path': '#16a34a',
    'trajectory': '#dc2626',
    'obstacle': '#7c3aed',
    'terrain': '#6b7280',
    'current': '#0891b2',
    'vehicle': '#f59e0b',
    'start': '#22c55e',
    'goal': '#ef4444',
    'water_surface': '#60a5fa',
    'target': '#FF6600',
    'dock': '#8B0000',
    'sensor_target': '#FFD700',
    'sensor_normal': '#00CED1',
    'history': '#2563eb',
    'desired': '#16a34a',
    'error': '#ef4444',
    'reward': '#f59e0b',
    'action': '#8b5cf6',
}

OBSTACLE_PATTERN_COLORS: Dict[str, str] = {
    'random_walk': '#22c55e',
    'current_drift': '#0ea5e9',
    'linear': '#f97316',
    'waypoint_path': '#f97316',
    'oscillating': '#eab308',
    'circular': '#a855f7',
    'static': '#7c3aed',
}

# AUV 模型颜色
AUV_BODY_COLOR = '#FF8C00'
AUV_FIN_COLOR = '#2F2F2F'
AUV_PROP_COLOR = '#1a1a1a'


# =============================================================================
# 公共工具函数
# =============================================================================

def resolve_bounds(source) -> Dict[str, Tuple[float, float]]:
    """
    统一边界解析逻辑。

    从环境对象 (env)、数据字典 (data) 或 BoundsConfig 对象中解析边界。

    Args:
        source: 环境对象、数据字典或 BoundsConfig 对象

    Returns:
        边界字典 {'x': (min, max), 'y': (min, max), 'z': (min, max)}
    """
    # 1. 尝试从 BoundsConfig 对象获取
    bounds_config = None
    if hasattr(source, 'bounds'):  # env 对象
        bounds_config = source.bounds
    elif isinstance(source, dict):  # data 字典
        bounds_config = source.get('bounds')
    elif hasattr(source, 'x_bounds'):  # 直接是 BoundsConfig
        bounds_config = source

    if bounds_config is not None:
        if hasattr(bounds_config, 'x_bounds'):
            return {
                'x': bounds_config.x_bounds,
                'y': bounds_config.y_bounds,
                'z': bounds_config.z_bounds,
            }
        elif isinstance(bounds_config, dict):
            return {
                'x': bounds_config.get('x', (-100, 100)),
                'y': bounds_config.get('y', (-50, 50)),
                'z': bounds_config.get('z', (-50, 0)),
            }

    # 2. 回退：从地形获取
    terrain = (
        getattr(source, 'terrain', None)
        or (source.get('terrain') if isinstance(source, dict) else None)
    )
    if terrain is not None and hasattr(terrain, 'x_min'):
        return {
            'x': (terrain.x_min, terrain.x_max),
            'y': (terrain.y_min, terrain.y_max),
            'z': (terrain.terrain_data.min(), 10),
        }

    # 3. 默认边界
    return {'x': (-100, 100), 'y': (-50, 50), 'z': (-50, 0)}


def create_rotation_matrix(
    roll: float, pitch: float, yaw: float
) -> np.ndarray:
    """
    创建 ZYX 欧拉角旋转矩阵。

    Args:
        roll: 横滚角 (rad)
        pitch: 俯仰角 (rad)
        yaw: 偏航角 (rad)

    Returns:
        3x3 旋转矩阵
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rz = np.array([[cy, -sy, 0],
                    [sy, cy, 0],
                    [0, 0, 1]])
    Ry = np.array([[cp, 0, sp],
                    [0, 1, 0],
                    [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0],
                    [0, cr, -sr],
                    [0, sr, cr]])

    return Rz @ Ry @ Rx

"""
Unified Waypoint Generation Module.

Provides consistent waypoint generation functions for all path types.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Literal
import numpy as np


@dataclass
class WaypointConfig:
    """Configuration for waypoint generation."""
    n_waypoints: int = 5
    mode: Literal['random', 'curved', 'straight', 'helix'] = 'random'
    depth_range: Tuple[float, float] = (-15.0, -5.0)
    spread: float = 100.0
    start_position: Optional[Tuple[float, float, float]] = None
    complexity: Literal['simple', 'medium', 'complex'] = 'medium'
    seed: Optional[int] = None


def generate_waypoints(
    n_waypoints: int = 5,
    mode: str = 'random',
    depth_range: Tuple[float, float] = (-15.0, -5.0),
    spread: float = 100.0,
    start_position: Optional[Tuple[float, float, float]] = None,
    complexity: str = 'medium',
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate waypoints for AUV path following."""
    if n_waypoints < 3:
        n_waypoints = 3

    min_depth, max_depth = depth_range
    if min_depth > max_depth:
        min_depth, max_depth = max_depth, min_depth

    if max_depth > 0:
        max_depth = min(max_depth, 0)

    depth_range = (min_depth, max_depth)

    if seed is not None:
        np.random.seed(seed)

    if start_position is not None:
        start = np.array(start_position)
    else:
        mid_depth = (min_depth + max_depth) / 2
        start = np.array([0.0, 0.0, mid_depth])

    if mode == 'straight':
        return _generate_straight(n_waypoints, depth_range, spread, start)
    elif mode == 'curved':
        return _generate_curved(n_waypoints, depth_range, spread, start, complexity)
    elif mode == 'helix':
        return _generate_helix(n_waypoints, depth_range, spread, start)
    else:
        return _generate_random(n_waypoints, depth_range, spread, start)


def _generate_random(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray
) -> np.ndarray:
    """Generate random 3D waypoints with depth constraints."""
    min_depth, max_depth = depth_range
    waypoints = [start.copy()]

    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints - 1):
        azimuth = np.random.uniform(-np.pi/4, np.pi/4)
        elevation = np.random.uniform(-np.pi/8, np.pi/8)

        x = waypoints[i][0] + segment_length * np.cos(azimuth) * np.cos(elevation)
        y = waypoints[i][1] + segment_length * np.sin(azimuth) * np.cos(elevation)
        z = waypoints[i][2] - segment_length * np.sin(elevation)

        z = np.clip(z, min_depth, max_depth)

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def _generate_curved(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray,
    complexity: str
) -> np.ndarray:
    """Generate curved S-curve waypoints."""
    min_depth, max_depth = depth_range
    curvature_scale = {'simple': 0.5, 'medium': 1.0, 'complex': 1.5}.get(complexity, 1.0)

    waypoints = []
    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)

        x = start[0] + i * segment_length

        y_amplitude = curvature_scale * spread * 0.3
        y = start[1] + y_amplitude * np.sin(2 * np.pi * t)
        y += curvature_scale * spread * 0.1 * np.sin(4 * np.pi * t + np.pi/4)
        y += np.random.uniform(-spread * 0.02, spread * 0.02)

        z_mid = (min_depth + max_depth) / 2
        z_amplitude = (max_depth - min_depth) / 3
        z = z_mid + z_amplitude * np.sin(np.pi * t)
        z += np.random.uniform(-abs(z_amplitude) * 0.1, abs(z_amplitude) * 0.1)

        z = np.clip(z, min_depth, max_depth)

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def _generate_straight(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray
) -> np.ndarray:
    """Generate straight line waypoints."""
    mid_depth = (depth_range[0] + depth_range[1]) / 2

    end = np.array([start[0] + spread, start[1], mid_depth])

    waypoints = []
    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        wp = start * (1 - t) + end * t
        waypoints.append(wp)

    return np.array(waypoints)


def _generate_helix(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray
) -> np.ndarray:
    """Generate helical/spiral waypoints."""
    min_depth, max_depth = depth_range
    waypoints = []

    radius = spread * 0.2
    pitch = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        angle = 2 * np.pi * t * 2

        x = start[0] + i * pitch
        y = start[1] + radius * np.sin(angle)

        z = max_depth + (min_depth - max_depth) * t

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def generate_terrain_following_waypoints(
    terrain: 'Terrain',
    n_waypoints: int = 6,
    spread: float = 100.0,
    clearance_range: Tuple[float, float] = (5.0, 12.0),
    lateral_variation: float = 0.3,
    complexity: str = 'medium',
    start_position: Optional[Tuple[float, float, float]] = None,
    seed: Optional[int] = None,
    safety_radius: float = 3.0,
) -> np.ndarray:
    """
    生成沿海底地形的航点。
    
    航点深度会根据地形自动调整，保持与海底的目标距离。
    这种路径适合海底测绘、管道检测等需要贴近海底作业的任务。
    
    注意：为确保横向安全，会在每个航点周围采样多个点的海床高度，
    取最高值作为参考，防止路径穿过岩石等突起。
    
    Args:
        terrain: 地形对象，用于获取海底深度信息
        n_waypoints: 航点数量
        spread: 路径总水平长度
        clearance_range: (min, max) 距海底距离范围，类似 depth_range
                         例如 (5, 12) 表示路径在海底上方 5-12 米变化
        lateral_variation: 横向变化系数 (0-1)，控制水平方向曲折程度
        complexity: 复杂度 ('simple', 'medium', 'complex')
        start_position: 起始位置 [x, y, z]
        seed: 随机种子
        safety_radius: 横向安全半径（米），用于采样周围区域的海床高度，
                       确保路径在该半径范围内不会碰撞岩石等突起
    
    Returns:
        航点数组 (n, 3)
        
    Example:
        >>> from gym_ocean.environment.terrain import Terrain
        >>> terrain = Terrain.generate_slope(seafloor_z=-50.0, shallow_z=-20.0)
        >>> waypoints = generate_terrain_following_waypoints(
        ...     terrain, n_waypoints=6, clearance_range=(5, 10)
        ... )
    """
    if n_waypoints < 3:
        n_waypoints = 3
    
    if seed is not None:
        np.random.seed(seed)
    
    # 解析 clearance_range
    min_clearance, max_clearance = clearance_range
    if min_clearance > max_clearance:
        min_clearance, max_clearance = max_clearance, min_clearance
    
    # 获取地形边界 (bounds 返回 {'x': (min, max), 'y': (min, max), 'z': ...})
    bounds = terrain.bounds
    x_bounds = bounds['x']
    y_bounds = bounds['y']
    
    # 确定起始位置
    if start_position is not None:
        start_x, start_y = start_position[0], start_position[1]
    else:
        # 从边界的一侧开始，确保路径有足够空间展开
        # 起始点在边界的左侧区域，留出足够的空间给 spread
        margin = 10.0  # 距边界的安全距离
        # 起始 x：从左侧边界开始，留出余量
        start_x = x_bounds[0] + margin + spread * 0.1
        # 起始 y：在中间区域随机化，允许一定的横向偏移
        y_center = (y_bounds[0] + y_bounds[1]) / 2
        y_range = (y_bounds[1] - y_bounds[0]) * 0.3  # 允许在中心 30% 范围内偏移
        start_y = y_center + np.random.uniform(-y_range / 2, y_range / 2)
    
    # 计算路径段长度
    segment_length = spread / max(n_waypoints - 1, 1)
    
    # 复杂度影响参数
    complexity_params = {
        'simple': {'turn_angle_max': np.pi / 8, 'y_amplitude': 0.15},
        'medium': {'turn_angle_max': np.pi / 4, 'y_amplitude': 0.25},
        'complex': {'turn_angle_max': np.pi / 3, 'y_amplitude': 0.35},
    }
    params = complexity_params.get(complexity, complexity_params['medium'])
    
    waypoints = []
    current_x, current_y = start_x, start_y
    current_heading = 0.0  # 初始朝向 (前进方向)
    
    for i in range(n_waypoints):
        # 获取周围区域的最高海床点，确保横向安全
        seafloor_z = _get_max_seafloor_z_in_radius(
            terrain, current_x, current_y, safety_radius
        )
        
        # 计算目标高度（距海底距离）- 在 clearance_range 内平滑变化
        t = i / max(n_waypoints - 1, 1)
        clearance = min_clearance + (max_clearance - min_clearance) * (
            0.5 + 0.5 * np.sin(2 * np.pi * t + np.random.uniform(-0.5, 0.5))
        )
        
        # 航点深度 = 海底深度 + 安全距离
        z = seafloor_z + clearance
        
        # 确保不超过水面
        z = min(z, -2.0)
        
        waypoints.append(np.array([current_x, current_y, z]))
        
        # 计算下一个航点的水平位置
        if i < n_waypoints - 1:
            # 航向变化（S形曲线效果）
            turn_angle = np.random.uniform(
                -params['turn_angle_max'] * lateral_variation,
                params['turn_angle_max'] * lateral_variation
            )
            current_heading += turn_angle
            
            # 限制航向变化范围，防止路径过于曲折
            current_heading = np.clip(current_heading, -np.pi / 3, np.pi / 3)
            
            # 计算下一个位置
            current_x += segment_length * np.cos(current_heading)
            current_y += segment_length * np.sin(current_heading)
            
            # 确保在地形边界内
            current_x = np.clip(current_x, x_bounds[0] + 5, x_bounds[1] - 5)
            current_y = np.clip(current_y, y_bounds[0] + 5, y_bounds[1] - 5)
    return np.array(waypoints)


def _get_max_seafloor_z_in_radius(
    terrain: 'Terrain',
    x: float,
    y: float,
    radius: float,
    n_samples: int = 8
) -> float:
    """
    获取指定半径范围内的最高海床点。
    
    在中心点周围采样多个点，返回最高的海床 z 坐标。
    这确保了如果附近有岩石等突起，航点会设置在安全高度。
    
    Args:
        terrain: 地形对象
        x, y: 中心位置
        radius: 采样半径（米）
        n_samples: 周围采样点数量（默认8个方向）
    
    Returns:
        该区域内最高的海床 z 坐标
    """
    # 从中心点开始
    max_z = terrain.get_seafloor_z(x, y)
    
    # 在周围 n_samples 个方向采样
    for i in range(n_samples):
        angle = 2 * np.pi * i / n_samples
        sample_x = x + radius * np.cos(angle)
        sample_y = y + radius * np.sin(angle)
        
        sample_z = terrain.get_seafloor_z(sample_x, sample_y)
        max_z = max(max_z, sample_z)
    
    return max_z


def validate_waypoints(waypoints: np.ndarray) -> dict:
    """Validate waypoints and return statistics."""
    wps = np.asarray(waypoints)

    z_values = wps[:, 2]
    segments = np.diff(wps, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    total_length = np.sum(segment_lengths)

    result = {
        'n_waypoints': len(wps),
        'total_length': total_length,
        'mean_segment_length': np.mean(segment_lengths),
        'z_min': z_values.min(),
        'z_max': z_values.max(),
        'z_range': z_values.max() - z_values.min(),
        'above_water': z_values.max() > 0,
        'valid': z_values.max() <= 0 and len(wps) >= 3,
    }

    if result['above_water']:
        result['warning'] = f"Path goes above water surface! Max z = {z_values.max():.2f}"

    return result


def print_waypoints(waypoints: np.ndarray, name: str = "Waypoints"):
    """Pretty print waypoints with statistics."""
    stats = validate_waypoints(waypoints)

    print(f"\n{name}:")
    print("-" * 50)
    for i, wp in enumerate(waypoints):
        print(f"  WP{i}: [{wp[0]:8.2f}, {wp[1]:8.2f}, {wp[2]:8.2f}]")
    print("-" * 50)
    print(f"  Total: {stats['n_waypoints']} waypoints, {stats['total_length']:.1f}m length")
    print(f"  Depth: [{stats['z_min']:.2f}, {stats['z_max']:.2f}]")
    if stats['above_water']:
        print(f"  WARNING: {stats['warning']}")
    print()

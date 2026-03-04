"""
Unified Waypoint Generation Module.

Provides consistent waypoint generation functions for all path types.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Literal
import numpy as np
from ....environment import Current, Terrain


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
    y_amplitude: float = 30.0,
    randomness: float = 0.3,
    start_position: Optional[Tuple[float, float, float]] = None,
    seed: Optional[int] = None,
    safety_radius: float = 3.0,
    current: 'Current' = None,
    eddy_safety_distance: float = 30.0,
) -> np.ndarray:
    """
    生成沿海底地形的 S 形航点。
    
    算法：
    1. 在 X 方向均匀分布航点（总跨度 = spread）
    2. Y 方向使用正弦曲线产生 S 形轨迹（振幅 = y_amplitude）
    3. Z 方向根据地形自动调整（保持 clearance_range 距离）
    4. 添加随机扰动（系数 = randomness）
    5. 如果提供 current，确保航点远离涡旋中心
    
    Args:
        terrain: 地形对象，用于获取海底深度
        n_waypoints: 航点数量
        spread: X 方向总长度（米）
        clearance_range: (min, max) 距海底距离范围
        y_amplitude: Y 方向最大偏移量（米）
                     0 = 直线, 20 = 轻微弯曲, 40 = 明显弯曲
        randomness: 随机扰动系数 (0-1)
        start_position: 起始位置 [x, y, z]
        seed: 随机种子
        safety_radius: 横向安全半径（米）
        current: 洋流对象 (可选, 用于涡旋规避)
        eddy_safety_distance: 距涡旋中心的安全距离 (m)
    
    Returns:
        航点数组 (n, 3)
    """
    if n_waypoints < 3:
        n_waypoints = 3
    
    if seed is not None:
        np.random.seed(seed)
    
    # 解析 clearance_range
    min_clearance, max_clearance = clearance_range
    if min_clearance > max_clearance:
        min_clearance, max_clearance = max_clearance, min_clearance
    
    # 获取地形边界
    bounds = terrain.bounds
    x_bounds = bounds['x']
    y_bounds = bounds['y']
    
    # 确定起始位置
    if start_position is not None:
        start_x, start_y = start_position[0], start_position[1]
    else:
        margin = 10.0
        start_x = x_bounds[0] + margin + spread * 0.1
        y_center = (y_bounds[0] + y_bounds[1]) / 2
        y_range = (y_bounds[1] - y_bounds[0]) * 0.3
        start_y = y_center + np.random.uniform(-y_range / 2, y_range / 2)
    
    # 计算每段长度
    segment_length = spread / max(n_waypoints - 1, 1)
    
    waypoints = []
    
    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)  # 进度 0 -> 1
        
        # === X 坐标：均匀分布 ===
        x = start_x + i * segment_length
        
        # === Y 坐标：S 形曲线 + 随机扰动 ===
        # 基础 S 形：使用完整正弦周期
        base_y_offset = y_amplitude * np.sin(2 * np.pi * t)
        
        # 随机扰动
        random_y_offset = randomness * y_amplitude * np.random.uniform(-0.5, 0.5)
        
        y = start_y + base_y_offset + random_y_offset
        
        # 确保在边界内
        x = np.clip(x, x_bounds[0] + 5, x_bounds[1] - 5)
        y = np.clip(y, y_bounds[0] + 5, y_bounds[1] - 5)

        # 涡旋规避：如果当前 (x, y) 不安全，在侧向搜索安全位置
        if current is not None and hasattr(current, 'is_safe_from_eddies'):
            if not current.is_safe_from_eddies(np.array([x, y, 0.0]), eddy_safety_distance):
                for attempt in range(1, 11):
                    offset = eddy_safety_distance * 0.5 * attempt
                    for sign in (1.0, -1.0):
                        y_cand = np.clip(y + offset * sign, y_bounds[0] + 5, y_bounds[1] - 5)
                        if current.is_safe_from_eddies(np.array([x, y_cand, 0.0]), eddy_safety_distance):
                            y = y_cand
                            break
                    else:
                        continue
                    break

        # === Z 坐标：跟随地形 ===
        seafloor_z = _get_max_seafloor_z_in_radius(terrain, x, y, safety_radius)
        
        clearance = min_clearance + (max_clearance - min_clearance) * (
            0.5 + 0.5 * np.sin(2 * np.pi * t + np.random.uniform(-0.5, 0.5))
        )
        
        z = seafloor_z + clearance
        z = min(z, -2.0)
        
        waypoints.append(np.array([x, y, z]))
    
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

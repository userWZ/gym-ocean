"""
航点生成模块。

提供三类航点生成函数，所有函数统一接收 ``rng: np.random.Generator``
作为第一个参数，杜绝全局 ``np.random`` 状态污染，保证 Gymnasium 种子隔离。

公开 API：
    - generate_waypoints                    QPMI 路径航点（straight/curved/helix/random）
    - generate_terrain_following_waypoints  贴地 S 形航点
    - generate_chain_waypoints              链式随机航点（点到点导航）

注意：本文件只生成“候选航点几何”。如果任务还需要构建 QPMI 曲线、生成障碍物
或记录 reference_length，由具体 env 或 PathGenerator 负责。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


# ================================================================
#  QPMI 路径航点
# ================================================================

def generate_waypoints(
    rng: np.random.Generator,
    *,
    n_waypoints: int = 5,
    mode: str = 'random',
    depth_range: Tuple[float, float] = (-15.0, -5.0),
    spread: float = 100.0,
    start_position: Optional[Tuple[float, float, float]] = None,
    complexity: str = 'medium',
) -> np.ndarray:
    """生成 QPMI 路径航点（straight / curved / helix / random）。

    Args:
        rng: Gymnasium np_random 生成器。
        n_waypoints: 航点数量（最少 3）。
        mode: 生成模式。
        depth_range: (min_depth, max_depth)，NED 坐标（负值）。
        spread: 路径 X 方向总跨度（m）。
        start_position: 起始 3D 坐标；为 None 时自动设在原点附近。
        complexity: curved 模式复杂度（simple / medium / complex）。

    Returns:
        航点数组 (n, 3)。
    """
    n_waypoints = max(n_waypoints, 3)

    # depth_range 使用 NED-like z 值；这里容忍用户把上下界写反。
    min_depth, max_depth = depth_range
    if min_depth > max_depth:
        min_depth, max_depth = max_depth, min_depth
    if max_depth > 0:
        # 航点不应高于水面，正 z 被压回 0 以下。
        max_depth = min(max_depth, 0)
    depth_range = (min_depth, max_depth)

    if start_position is not None:
        start = np.array(start_position)
    else:
        mid_depth = (min_depth + max_depth) / 2
        start = np.array([0.0, 0.0, mid_depth])

    dispatch = {
        'straight': _generate_straight,
        'curved': _generate_curved,
        'helix': _generate_helix,
    }
    # 未知 mode 退回 random，便于 YAML 配置试验时不直接中断。
    fn = dispatch.get(mode, _generate_random)
    if mode == 'curved':
        return fn(rng, n_waypoints, depth_range, spread, start, complexity)
    return fn(rng, n_waypoints, depth_range, spread, start)


def _generate_random(
    rng: np.random.Generator,
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray,
) -> np.ndarray:
    """逐段随机采样航向/俯仰，生成整体向前推进的折线路径。"""
    min_depth, max_depth = depth_range
    waypoints = [start.copy()]
    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints - 1):
        # 限制航向/俯仰随机范围，避免路径绕回或垂直变化过猛。
        azimuth = rng.uniform(-np.pi / 4, np.pi / 4)
        elevation = rng.uniform(-np.pi / 8, np.pi / 8)
        x = waypoints[i][0] + segment_length * np.cos(azimuth) * np.cos(elevation)
        y = waypoints[i][1] + segment_length * np.sin(azimuth) * np.cos(elevation)
        z = waypoints[i][2] - segment_length * np.sin(elevation)
        z = np.clip(z, min_depth, max_depth)
        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def _generate_curved(
    rng: np.random.Generator,
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray,
    complexity: str,
) -> np.ndarray:
    """生成平滑曲线路径航点。"""
    min_depth, max_depth = depth_range
    curvature_scale = {'simple': 0.5, 'medium': 1.0, 'complex': 1.5}.get(complexity, 1.0)
    waypoints = []
    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        # x 单调前进，y 由一阶/二阶正弦叠加形成曲率变化。
        x = start[0] + i * segment_length
        y_amplitude = curvature_scale * spread * 0.3
        y = start[1] + y_amplitude * np.sin(2 * np.pi * t)
        y += curvature_scale * spread * 0.1 * np.sin(4 * np.pi * t + np.pi / 4)
        y += rng.uniform(-spread * 0.02, spread * 0.02)

        # z 在中段略有起伏，模拟深度变化但保持在 depth_range 内。
        z_mid = (min_depth + max_depth) / 2
        z_amplitude = (max_depth - min_depth) / 3
        z = z_mid + z_amplitude * np.sin(np.pi * t)
        z += rng.uniform(-abs(z_amplitude) * 0.1, abs(z_amplitude) * 0.1)
        z = np.clip(z, min_depth, max_depth)

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def _generate_straight(
    rng: np.random.Generator,
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray,
) -> np.ndarray:
    """生成起点到终点的线性插值航点。"""
    mid_depth = (depth_range[0] + depth_range[1]) / 2
    end = np.array([start[0] + spread, start[1], mid_depth])
    waypoints = []
    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        # 使用线性插值而不是只返回两个点，保证 QPMI 有足够控制点。
        waypoints.append(start * (1 - t) + end * t)
    return np.array(waypoints)


def _generate_helix(
    rng: np.random.Generator,
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray,
) -> np.ndarray:
    """生成螺旋型控制航点。"""
    min_depth, max_depth = depth_range
    waypoints = []
    radius = spread * 0.2
    pitch = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        angle = 2 * np.pi * t * 2
        # x 方向持续推进，y 方向绕圈，z 从浅到深/深到浅线性变化。
        x = start[0] + i * pitch
        y = start[1] + radius * np.sin(angle)
        z = max_depth + (min_depth - max_depth) * t
        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


# ================================================================
#  贴地航点
# ================================================================

def generate_terrain_following_waypoints(
    rng: np.random.Generator,
    terrain,
    *,
    n_waypoints: int = 6,
    spread: float = 100.0,
    clearance_range: Tuple[float, float] = (5.0, 12.0),
    y_amplitude: float = 30.0,
    randomness: float = 0.3,
    start_position: Optional[Tuple[float, float, float]] = None,
    safety_radius: float = 3.0,
    current=None,
    eddy_safety_distance: float = 30.0,
) -> np.ndarray:
    """生成沿海底地形的 S 形航点。

    算法：
    1. X 方向均匀分布航点（总跨度 = spread）
    2. Y 方向正弦 S 形 + 随机扰动
    3. Z 方向跟随地形（保持 clearance_range 距离）
    4. 涡旋规避（如提供 current）

    Args:
        rng: Gymnasium np_random 生成器。
        terrain: 地形对象。
        n_waypoints: 航点数量（最少 3）。
        spread: X 方向总长度（m）。
        clearance_range: (min, max) 距海底距离范围（m）。
        y_amplitude: Y 方向最大偏移（m）。
        randomness: 随机扰动系数 (0-1)。
        start_position: 起始位置 [x, y, z]。
        safety_radius: 横向安全半径（m）。
        current: 洋流对象（可选，用于涡旋规避）。
        eddy_safety_distance: 距涡旋中心的安全距离（m）。

    Returns:
        航点数组 (n, 3)。
    """
    n_waypoints = max(n_waypoints, 3)

    # clearance_range 是相对海底的正距离，不是绝对 z。
    min_clearance, max_clearance = clearance_range
    if min_clearance > max_clearance:
        min_clearance, max_clearance = max_clearance, min_clearance

    bounds = terrain.bounds
    x_bounds = bounds['x']
    y_bounds = bounds['y']

    if start_position is not None:
        # TerrainFollowingEnv 通常传入车辆出生点，使参考路径从当前位置附近开始。
        start_x, start_y = start_position[0], start_position[1]
    else:
        margin = 10.0
        start_x = x_bounds[0] + margin + spread * 0.1
        y_center = (y_bounds[0] + y_bounds[1]) / 2
        y_range = (y_bounds[1] - y_bounds[0]) * 0.3
        start_y = y_center + rng.uniform(-y_range / 2, y_range / 2)

    segment_length = spread / max(n_waypoints - 1, 1)
    waypoints = []

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)

        # 水平几何：x 单调推进，y 为 S 形基线叠加有限随机扰动。
        x = start_x + i * segment_length
        base_y_offset = y_amplitude * np.sin(2 * np.pi * t)
        random_y_offset = randomness * y_amplitude * rng.uniform(-0.5, 0.5)
        y = start_y + base_y_offset + random_y_offset

        x = np.clip(x, x_bounds[0] + 5, x_bounds[1] - 5)
        y = np.clip(y, y_bounds[0] + 5, y_bounds[1] - 5)

        if current is not None and hasattr(current, 'is_safe_from_eddies'):
            if not current.is_safe_from_eddies(np.array([x, y, 0.0]), eddy_safety_distance):
                # 涡旋规避只在 y 方向尝试平移，避免破坏 x 方向进度。
                for attempt in range(1, 11):
                    offset = eddy_safety_distance * 0.5 * attempt
                    for sign in (1.0, -1.0):
                        y_cand = np.clip(
                            y + offset * sign, y_bounds[0] + 5, y_bounds[1] - 5)
                        if current.is_safe_from_eddies(
                                np.array([x, y_cand, 0.0]), eddy_safety_distance):
                            y = y_cand
                            break
                    else:
                        continue
                    break

        seafloor_z = _get_max_seafloor_z_in_radius(terrain, x, y, safety_radius)
        # 在 clearance_range 内平滑变化 clearance，让任务不是恒定高度直线。
        clearance = min_clearance + (max_clearance - min_clearance) * (
            0.5 + 0.5 * np.sin(2 * np.pi * t + rng.uniform(-0.5, 0.5))
        )
        z = seafloor_z + clearance
        # 保留至少 2m 水面余量。
        z = min(z, -2.0)

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def generate_terrain_following_xy_waypoints(
    rng: np.random.Generator,
    terrain,
    *,
    n_waypoints: int = 6,
    spread: float = 100.0,
    y_amplitude: float = 30.0,
    randomness: float = 0.3,
    start_position: Optional[Tuple[float, float, float]] = None,
    current=None,
    eddy_safety_distance: float = 30.0,
) -> np.ndarray:
    """生成地形跟踪 v2 使用的水平 XY 路线航点。

    垂向目标由 ``terrain(x, y) + target_clearance`` 派生，XY 路线只负责
    水平进度和横向误差，避免 3D 插值路径在复杂地形中穿入海床。
    """
    n_waypoints = max(n_waypoints, 2)
    bounds = terrain.bounds
    x_bounds = bounds['x']
    y_bounds = bounds['y']

    if start_position is not None:
        start_x, start_y = start_position[0], start_position[1]
    else:
        margin = 10.0
        start_x = x_bounds[0] + margin + spread * 0.1
        y_center = (y_bounds[0] + y_bounds[1]) / 2
        y_range = (y_bounds[1] - y_bounds[0]) * 0.3
        start_y = y_center + rng.uniform(-y_range / 2, y_range / 2)

    segment_length = spread / max(n_waypoints - 1, 1)
    waypoints = []

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        x = start_x + i * segment_length
        base_y_offset = y_amplitude * np.sin(2 * np.pi * t)
        random_y_offset = randomness * y_amplitude * rng.uniform(-0.5, 0.5)
        y = start_y + base_y_offset + random_y_offset

        x = np.clip(x, x_bounds[0] + 5, x_bounds[1] - 5)
        y = np.clip(y, y_bounds[0] + 5, y_bounds[1] - 5)

        if current is not None and hasattr(current, 'is_safe_from_eddies'):
            if not current.is_safe_from_eddies(np.array([x, y, 0.0]), eddy_safety_distance):
                for attempt in range(1, 11):
                    offset = eddy_safety_distance * 0.5 * attempt
                    for sign in (1.0, -1.0):
                        y_cand = np.clip(
                            y + offset * sign, y_bounds[0] + 5, y_bounds[1] - 5)
                        if current.is_safe_from_eddies(
                                np.array([x, y_cand, 0.0]), eddy_safety_distance):
                            y = y_cand
                            break
                    else:
                        continue
                    break

        waypoints.append(np.array([x, y]))

    return np.array(waypoints)


def _get_max_seafloor_z_in_radius(
    terrain,
    x: float,
    y: float,
    radius: float,
    n_samples: int = 8,
) -> float:
    """获取指定半径范围内最高海床点的 z 坐标。

    使用最高海床而非中心点海床，可以给 AUV 半径/传感器噪声留出侧向安全余量。
    """
    max_z = terrain.get_seafloor_z(x, y)
    for i in range(n_samples):
        angle = 2 * np.pi * i / n_samples
        sz = terrain.get_seafloor_z(x + radius * np.cos(angle),
                                    y + radius * np.sin(angle))
        max_z = max(max_z, sz)
    return max_z


# ================================================================
#  链式随机航点（点到点导航）
# ================================================================

def generate_chain_waypoints(
    rng: np.random.Generator,
    *,
    n_waypoints: int = 5,
    leg_distance_range: Tuple[float, float] = (30.0, 80.0),
    depth_range: Tuple[float, float] = (-50.0, -5.0),
    x_bounds: Tuple[float, float] = (-200.0, 200.0),
    y_bounds: Tuple[float, float] = (-200.0, 200.0),
    margin: float = 30.0,
    max_turn_angle: float = 2 * np.pi / 3,
    terrain=None,
    terrain_clearance: float = 5.0,
) -> List[np.ndarray]:
    """链式随机航点生成（每个航点在前一个的指定距离范围内）。

    特性：
    - 相邻段转角限制（默认 ±120°），避免 180° 掉头
    - 边界感知（自动裁剪到安全区域）
    - 地形避让（保持 terrain_clearance 距海底距离）

    Args:
        rng: Gymnasium np_random 生成器。
        n_waypoints: 航点总数（含起点）。
        leg_distance_range: 相邻航点间距范围 (min, max)（m）。
        depth_range: 深度范围 (z_min, z_max)。
        x_bounds: X 方向边界 (min, max)。
        y_bounds: Y 方向边界 (min, max)。
        margin: 距边界的安全余量（m）。
        max_turn_angle: 相邻段最大转角（rad）。
        terrain: 地形对象（可选）。
        terrain_clearance: 距海底最小距离（m）。

    Returns:
        航点列表 [np.ndarray(3), ...]。
    """
    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    z_min, z_max = depth_range

    # 起点在安全边界内采样，后续航点以链式方式从前一个航点延伸。
    start = np.array([
        rng.uniform(x_min + margin, x_max - margin),
        rng.uniform(y_min + margin, y_max - margin),
        rng.uniform(z_min, z_max),
    ])
    if terrain is not None:
        seafloor_z = terrain.get_seafloor_z(start[0], start[1])
        # 起点深度至少高出海底 terrain_clearance。
        start[2] = max(start[2], seafloor_z + terrain_clearance)
    start[2] = np.clip(start[2], z_min, z_max)

    waypoints: List[np.ndarray] = [start]
    incoming_azimuth: Optional[float] = None

    for _ in range(n_waypoints - 1):
        prev = waypoints[-1]
        wp = _sample_chain_waypoint(
            rng, prev,
            x_min=x_min, x_max=x_max,
            y_min=y_min, y_max=y_max,
            z_min=z_min, z_max=z_max,
            margin=margin,
            leg_distance_range=leg_distance_range,
            max_turn_angle=max_turn_angle,
            incoming_azimuth=incoming_azimuth,
            terrain=terrain,
            terrain_clearance=terrain_clearance,
        )
        waypoints.append(wp)
        delta_xy = wp[:2] - prev[:2]
        if np.linalg.norm(delta_xy) > 1e-3:
            # 下一段的航向采样会围绕 incoming_azimuth，形成转角约束。
            incoming_azimuth = float(np.arctan2(delta_xy[1], delta_xy[0]))

    return waypoints


def _sample_chain_waypoint(
    rng: np.random.Generator,
    prev: np.ndarray,
    *,
    x_min: float, x_max: float,
    y_min: float, y_max: float,
    z_min: float, z_max: float,
    margin: float,
    leg_distance_range: Tuple[float, float],
    max_turn_angle: float,
    incoming_azimuth: Optional[float],
    terrain,
    terrain_clearance: float,
) -> np.ndarray:
    """在 prev 附近采样下一个合法航点（reject sampling）。"""
    lo, hi = leg_distance_range
    for _ in range(50):
        dist = rng.uniform(lo, hi)
        if incoming_azimuth is not None:
            # 有前一段方向时，限制相邻航段转角，避免 180 度来回抖动。
            delta_az = rng.uniform(-max_turn_angle, max_turn_angle)
            azimuth = incoming_azimuth + delta_az
        else:
            azimuth = rng.uniform(0, 2 * np.pi)
        pitch = rng.uniform(-0.3, 0.3)

        dx = dist * np.cos(pitch) * np.cos(azimuth)
        dy = dist * np.cos(pitch) * np.sin(azimuth)
        dz = dist * np.sin(pitch)

        x = np.clip(prev[0] + dx, x_min + margin, x_max - margin)
        y = np.clip(prev[1] + dy, y_min + margin, y_max - margin)
        z = prev[2] + dz

        if terrain is not None:
            seafloor_z = terrain.get_seafloor_z(x, y)
            if z < seafloor_z + terrain_clearance:
                # 深度太低时抬升到安全 clearance。
                z = seafloor_z + terrain_clearance
            if z > z_max:
                # 抬升后超过水面/深度上界则放弃本次候选。
                continue
        z = np.clip(z, z_min, z_max)

        if x_min + margin <= x <= x_max - margin and y_min + margin <= y <= y_max - margin:
            return np.array([x, y, z])

    # 如果多次采样都失败，返回裁剪后的原位置，保证函数总能返回合法数组。
    return np.array([
        np.clip(prev[0], x_min + margin, x_max - margin),
        np.clip(prev[1], y_min + margin, y_max - margin),
        np.clip(prev[2], z_min, z_max),
    ])


# ================================================================
#  内部工具（不导出）
# ================================================================

def validate_waypoints(waypoints: np.ndarray) -> dict:
    """航点统计与验证（调试用）。"""
    wps = np.asarray(waypoints)
    z_values = wps[:, 2]
    segments = np.diff(wps, axis=0)
    segment_lengths = np.linalg.norm(segments, axis=1)
    return {
        'n_waypoints': len(wps),
        'total_length': float(np.sum(segment_lengths)),
        'mean_segment_length': float(np.mean(segment_lengths)),
        'z_min': float(z_values.min()),
        'z_max': float(z_values.max()),
        'z_range': float(z_values.max() - z_values.min()),
        'above_water': bool(z_values.max() > 0),
        'valid': bool(z_values.max() <= 0 and len(wps) >= 3),
    }


def print_waypoints(waypoints: np.ndarray, name: str = "Waypoints"):
    """航点漂亮打印（调试用）。"""
    stats = validate_waypoints(waypoints)
    print(f"\n{name}:")
    print("-" * 50)
    for i, wp in enumerate(waypoints):
        print(f"  WP{i}: [{wp[0]:8.2f}, {wp[1]:8.2f}, {wp[2]:8.2f}]")
    print("-" * 50)
    print(f"  Total: {stats['n_waypoints']} waypoints, {stats['total_length']:.1f}m length")
    print(f"  Depth: [{stats['z_min']:.2f}, {stats['z_max']:.2f}]")
    if stats['above_water']:
        print(f"  WARNING: Path goes above water surface! Max z = {stats['z_max']:.2f}")
    print()

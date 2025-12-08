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

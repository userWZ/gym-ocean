"""
Unified Waypoint Generation Module

Provides consistent waypoint generation functions for all path types,
ensuring paths stay underwater and respect configuration parameters.

Usage:
    from gym_ocean.utils.waypoint_generator import generate_waypoints

    # Random path (respects depth_range)
    wps = generate_waypoints(
        n_waypoints=5,
        mode='random',
        depth_range=(-15, -5),
        spread=100
    )

    # Curved S-curve path
    wps = generate_waypoints(
        n_waypoints=8,
        mode='curved',
        depth_range=(-20, -10),
        spread=150,
        complexity='medium'
    )

    # Straight line path
    wps = generate_waypoints(
        n_waypoints=3,
        mode='straight',
        depth_range=(-10, -10),
        spread=100
    )
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, Literal
import numpy as np


@dataclass
class WaypointConfig:
    """Configuration for waypoint generation."""
    n_waypoints: int = 5
    mode: Literal['random', 'curved', 'straight', 'helix'] = 'random'
    depth_range: Tuple[float, float] = (-15.0, -5.0)  # (min_depth, max_depth), negative = underwater
    spread: float = 100.0  # Total path length in x direction
    start_position: Optional[Tuple[float, float, float]] = None  # Custom start, default (0, 0, mid_depth)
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
    """
    Generate waypoints for AUV path following.

    This is the unified entry point for all waypoint generation. It ensures
    that generated paths stay within the specified depth range (underwater).

    Args:
        n_waypoints: Number of waypoints (minimum 3 for QPMI interpolation)
        mode: Generation mode
            - 'random': Random walk with depth constraints
            - 'curved': Smooth S-curve pattern
            - 'straight': Direct line between start and end
            - 'helix': Helical/spiral pattern
        depth_range: (min_z, max_z) tuple, both should be negative for underwater
        spread: Total horizontal distance (x-direction) covered by path
        start_position: Custom start position (x, y, z), default is (0, 0, mid_depth)
        complexity: For curved mode - 'simple', 'medium', 'complex'
        seed: Random seed for reproducibility

    Returns:
        np.ndarray of shape (n_waypoints, 3) containing [x, y, z] coordinates

    Note:
        - z values are negative (underwater), with z=0 being water surface
        - depth_range should have both values <= 0
        - Paths always progress in positive x direction
    """
    if n_waypoints < 3:
        n_waypoints = 3  # Minimum for QPMI interpolation

    # Validate and fix depth_range
    min_depth, max_depth = depth_range
    if min_depth > max_depth:
        min_depth, max_depth = max_depth, min_depth

    # Ensure underwater (warn but continue if above water)
    if max_depth > 0:
        print(f"Warning: depth_range max ({max_depth}) is above water surface. Clamping to 0.")
        max_depth = min(max_depth, 0)

    depth_range = (min_depth, max_depth)

    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)

    # Determine start position
    if start_position is not None:
        start = np.array(start_position)
    else:
        mid_depth = (min_depth + max_depth) / 2
        start = np.array([0.0, 0.0, mid_depth])

    # Generate based on mode
    if mode == 'straight':
        return _generate_straight(n_waypoints, depth_range, spread, start)
    elif mode == 'curved':
        return _generate_curved(n_waypoints, depth_range, spread, start, complexity)
    elif mode == 'helix':
        return _generate_helix(n_waypoints, depth_range, spread, start)
    else:  # 'random' or default
        return _generate_random(n_waypoints, depth_range, spread, start)


def _generate_random(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray
) -> np.ndarray:
    """
    Generate random 3D waypoints with depth constraints.

    Creates a random walk path that stays within the specified depth range.
    """
    min_depth, max_depth = depth_range
    waypoints = [start.copy()]

    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints - 1):
        # Random direction (mostly forward, limited lateral/vertical deviation)
        azimuth = np.random.uniform(-np.pi/4, np.pi/4)
        elevation = np.random.uniform(-np.pi/8, np.pi/8)

        # Calculate next position
        x = waypoints[i][0] + segment_length * np.cos(azimuth) * np.cos(elevation)
        y = waypoints[i][1] + segment_length * np.sin(azimuth) * np.cos(elevation)
        z = waypoints[i][2] - segment_length * np.sin(elevation)

        # Clamp z to depth range (ensure underwater)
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
    """
    Generate curved S-curve waypoints.

    Creates smooth sinusoidal pattern in 3D space for testing path following.
    """
    min_depth, max_depth = depth_range
    curvature_scale = {'simple': 0.5, 'medium': 1.0, 'complex': 1.5}.get(complexity, 1.0)

    waypoints = []
    segment_length = spread / max(n_waypoints - 1, 1)

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)  # Normalized [0, 1]

        # X: Progressive forward motion
        x = start[0] + i * segment_length

        # Y: Sinusoidal lateral movement (S-curve)
        y_amplitude = curvature_scale * spread * 0.3
        y = start[1] + y_amplitude * np.sin(2 * np.pi * t)
        # Add secondary frequency for complexity
        y += curvature_scale * spread * 0.1 * np.sin(4 * np.pi * t + np.pi/4)
        # Small noise
        y += np.random.uniform(-spread * 0.02, spread * 0.02)

        # Z: Gradual depth variation within range
        z_mid = (min_depth + max_depth) / 2
        z_amplitude = (max_depth - min_depth) / 3
        z = z_mid + z_amplitude * np.sin(np.pi * t)
        z += np.random.uniform(-abs(z_amplitude) * 0.1, abs(z_amplitude) * 0.1)

        # Clamp to ensure within depth range
        z = np.clip(z, min_depth, max_depth)

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


def _generate_straight(
    n_waypoints: int,
    depth_range: Tuple[float, float],
    spread: float,
    start: np.ndarray
) -> np.ndarray:
    """
    Generate straight line waypoints.

    Simple path from start to end, useful for basic testing.
    """
    mid_depth = (depth_range[0] + depth_range[1]) / 2

    # End position
    end = np.array([start[0] + spread, start[1], mid_depth])

    # Interpolate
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
    """
    Generate helical/spiral waypoints.

    Creates a 3D spiral pattern, useful for testing complex maneuvers.
    """
    min_depth, max_depth = depth_range
    waypoints = []

    radius = spread * 0.2  # Helix radius
    pitch = spread / max(n_waypoints - 1, 1)  # Forward progress per waypoint

    for i in range(n_waypoints):
        t = i / max(n_waypoints - 1, 1)
        angle = 2 * np.pi * t * 2  # Two full rotations

        x = start[0] + i * pitch
        y = start[1] + radius * np.sin(angle)

        # Depth varies linearly from max to min
        z = max_depth + (min_depth - max_depth) * t

        waypoints.append(np.array([x, y, z]))

    return np.array(waypoints)


# =============================================================================
# Utility functions
# =============================================================================

def validate_waypoints(waypoints: np.ndarray) -> dict:
    """
    Validate waypoints and return statistics.

    Args:
        waypoints: Array of shape (n, 3)

    Returns:
        Dictionary with validation results and statistics
    """
    wps = np.asarray(waypoints)

    # Calculate statistics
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

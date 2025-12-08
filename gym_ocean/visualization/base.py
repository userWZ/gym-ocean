"""
Base visualization utilities and shared components.

Provides common drawing functions, color schemes, and utilities
used across all task visualizers.
"""

from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, FancyArrowPatch
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class VisualizationConfig:
    """Visualization configuration with sensible defaults."""

    # Colors (clean, professional palette)
    colors: Dict[str, str] = field(default_factory=lambda: {
        # Environment
        'path': '#16a34a',           # Green - reference path
        'trajectory': '#dc2626',      # Red - AUV trajectory
        'obstacle': '#7c3aed',        # Purple - obstacles
        'terrain': '#6b7280',         # Gray - seafloor
        'current': '#0891b2',         # Cyan - ocean current
        'water_surface': '#60a5fa',   # Light blue - water surface

        # Vehicle and sensors
        'vehicle': '#f59e0b',         # Orange - vehicle marker
        'sonar_hit': '#ef4444',       # Red - sonar hit
        'sonar_clear': '#22c55e',     # Green - sonar clear

        # Task elements
        'target': '#ef4444',          # Red - target position
        'tolerance': '#22c55e',       # Green - tolerance zone
        'start': '#22c55e',           # Green - start position
        'goal': '#ef4444',            # Red - goal position
        'progress': '#3b82f6',        # Blue - progress indicator
        'warning': '#f59e0b',         # Orange - warning

        # Coverage specific
        'covered': '#22c55e',         # Green - covered area
        'uncovered': '#fee2e2',       # Light red - uncovered
        'bounds': '#dc2626',          # Red - task bounds
    })

    # Figure sizes
    render_figsize: Tuple[int, int] = (18, 10)
    static_figsize: Tuple[int, int] = (14, 10)

    # History buffer size
    history_length: int = 1000

    # Render settings
    render_fps: int = 10
    sonar_alpha: float = 0.6
    trajectory_linewidth: float = 2.0

    # 3D environment settings
    show_water_surface: bool = True


# =============================================================================
# Shared Drawing Utilities
# =============================================================================

def draw_sphere(
    ax: Axes3D,
    center: np.ndarray,
    radius: float,
    color: str = 'blue',
    alpha: float = 0.3,
    resolution: int = 15
) -> None:
    """Draw a sphere in 3D."""
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution // 2)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=alpha, shade=True)


def draw_circle_2d(
    ax: plt.Axes,
    center: Tuple[float, float],
    radius: float,
    color: str = 'blue',
    alpha: float = 0.3,
    fill: bool = True,
    linestyle: str = '-',
    linewidth: float = 2.0,
    label: Optional[str] = None
) -> Circle:
    """Draw a circle in 2D."""
    circle = Circle(
        center, radius,
        fill=fill,
        facecolor=color if fill else 'none',
        edgecolor=color,
        alpha=alpha,
        linestyle=linestyle,
        linewidth=linewidth,
        label=label
    )
    ax.add_patch(circle)
    return circle


def draw_arrow_2d(
    ax: plt.Axes,
    start: Tuple[float, float],
    direction: Tuple[float, float],
    length: float = 5.0,
    color: str = 'red',
    head_width: float = 2.0,
    head_length: float = 1.0,
    alpha: float = 0.8
) -> None:
    """Draw an arrow in 2D."""
    dx = length * direction[0]
    dy = length * direction[1]
    ax.arrow(
        start[0], start[1], dx, dy,
        head_width=head_width,
        head_length=head_length,
        fc=color, ec=color,
        alpha=alpha
    )


def draw_bounds_2d(
    ax: plt.Axes,
    bounds: Tuple[float, float, float, float],
    color: str = '#dc2626',
    linestyle: str = '--',
    linewidth: float = 2.0,
    label: Optional[str] = 'Bounds'
) -> None:
    """Draw rectangular bounds in 2D. bounds = (x_min, x_max, y_min, y_max)"""
    x_min, x_max, y_min, y_max = bounds
    ax.plot(
        [x_min, x_max, x_max, x_min, x_min],
        [y_min, y_min, y_max, y_max, y_min],
        color=color, linestyle=linestyle, linewidth=linewidth,
        label=label
    )


def draw_progress_bar(
    ax: plt.Axes,
    progress: float,
    target: Optional[float] = None,
    color: str = '#22c55e',
    target_color: str = '#dc2626',
    title: str = 'Progress'
) -> None:
    """Draw a horizontal progress bar."""
    ax.barh(0, progress, height=0.5, color=color, alpha=0.7)
    ax.barh(0, 1.0, height=0.5, color='#e5e7eb', alpha=0.3)

    if target is not None:
        ax.axvline(x=target, color=target_color, linestyle='--', linewidth=2)

    ax.set_xlim([0, 1])
    ax.set_ylim([-0.5, 0.5])
    ax.set_yticks([])
    ax.set_title(f"{title}: {progress:.1%}")


def get_bounds_from_path(path, margin: float = 20.0) -> Dict[str, Tuple[float, float]]:
    """Extract bounds from a path object."""
    bounds = {
        'x': (-10, 50),
        'y': (-30, 30),
        'z': (-50, 10)
    }

    if path is not None and hasattr(path, 'waypoints'):
        wps = np.asarray(path.waypoints)
        bounds['x'] = (wps[:, 0].min() - margin, wps[:, 0].max() + margin)
        bounds['y'] = (wps[:, 1].min() - margin, wps[:, 1].max() + margin)
        z_min = wps[:, 2].min() - 10
        bounds['z'] = (z_min, 10)

    return bounds


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


# =============================================================================
# Color Utilities
# =============================================================================

def get_heatmap_color(value: float, cmap_name: str = 'YlGn') -> str:
    """Get color from a colormap based on value [0, 1]."""
    cmap = plt.cm.get_cmap(cmap_name)
    return cmap(value)


def blend_colors(color1: str, color2: str, ratio: float = 0.5) -> str:
    """Blend two colors."""
    import matplotlib.colors as mcolors
    c1 = np.array(mcolors.to_rgb(color1))
    c2 = np.array(mcolors.to_rgb(color2))
    blended = c1 * (1 - ratio) + c2 * ratio
    return mcolors.to_hex(blended)

"""
Base class for task-specific visualizers.

Each task implements its own visualizer that inherits from TaskVisualizer
and provides task-specific drawing methods.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class TaskVisualizer(ABC):
    """
    Abstract base class for task-specific visualizers.

    Each task type should implement its own visualizer that handles
    drawing task-specific elements (targets, bounds, progress indicators, etc.)

    Subclasses must implement:
        - draw_3d(): Draw task elements in 3D view
        - draw_top_view(): Draw task elements in top-down (XY) view
        - draw_side_view(): Draw task elements in side (XZ) view
        - draw_info_panel(): Draw task-specific info panel

    Optional methods to override:
        - draw_metrics(): Draw task-specific metric time series
        - get_task_info(): Return task info dict for display

    Example:
        class HoverVisualizer(TaskVisualizer):
            task_name = "hover"

            def draw_3d(self, ax, env, **kwargs):
                target = env.task.target_position
                ax.scatter(*target, c='red', s=200, marker='*')

            def draw_top_view(self, ax, env, **kwargs):
                ...
    """

    # Task name - should match the task's name attribute
    task_name: str = "unknown"

    # Default colors for common elements
    DEFAULT_COLORS = {
        'target': '#ef4444',          # Red
        'tolerance': '#22c55e',       # Green
        'progress': '#3b82f6',        # Blue
        'warning': '#f59e0b',         # Orange
        'bounds': '#dc2626',          # Red
        'covered': '#22c55e',         # Green
        'uncovered': '#fecaca',       # Light red
        'path': '#16a34a',            # Green
        'trajectory': '#dc2626',      # Red
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the task visualizer.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.colors = {**self.DEFAULT_COLORS, **self.config.get('colors', {})}

    # =========================================================================
    # Abstract methods - must be implemented by subclasses
    # =========================================================================

    @abstractmethod
    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """
        Draw task-specific elements in 3D view.

        Args:
            ax: Matplotlib 3D axis
            env: Environment instance
            **kwargs: Additional drawing options
        """
        pass

    @abstractmethod
    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        Draw task-specific elements in top-down (XY) view.

        Args:
            ax: Matplotlib 2D axis
            env: Environment instance
            **kwargs: Additional drawing options
        """
        pass

    @abstractmethod
    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        Draw task-specific elements in side (XZ) view.

        Args:
            ax: Matplotlib 2D axis
            env: Environment instance
            **kwargs: Additional drawing options
        """
        pass

    @abstractmethod
    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """
        Draw task-specific information panel.

        Args:
            ax: Matplotlib axis (will be used as text area)
            env: Environment instance
            **kwargs: Additional options
        """
        pass

    # =========================================================================
    # Optional methods - can be overridden by subclasses
    # =========================================================================

    def draw_metrics(
        self,
        ax: plt.Axes,
        env: Any,
        history: Dict[str, np.ndarray],
        **kwargs
    ) -> None:
        """
        Draw task-specific metric time series.

        Override this method to add custom metrics plots.

        Args:
            ax: Matplotlib axis
            env: Environment instance
            history: Dictionary of history arrays (time, position, etc.)
            **kwargs: Additional options
        """
        pass

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """
        Get task-specific information for display.

        Returns:
            Dictionary of task info key-value pairs
        """
        info = {'task_name': self.task_name}

        if hasattr(env, 'task'):
            task = env.task
            info['progress'] = task.get_progress({}) if hasattr(task, 'get_progress') else 0.0

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """
        Get task-specific bounds for axis limits.

        Returns:
            Dictionary with 'x', 'y', 'z' keys mapping to (min, max) tuples,
            or None to use default bounds
        """
        return None

    # =========================================================================
    # Utility methods - available to all subclasses
    # =========================================================================

    def _get_task(self, env: Any) -> Optional[Any]:
        """Safely get task from environment."""
        return getattr(env, 'task', None)

    def _get_vehicle(self, env: Any) -> Optional[Any]:
        """Safely get vehicle from environment."""
        return getattr(env, 'vehicle', None)

    def _get_position(self, env: Any) -> np.ndarray:
        """Get current vehicle position."""
        vehicle = self._get_vehicle(env)
        if vehicle is not None and hasattr(vehicle, 'position'):
            return vehicle.position
        return np.zeros(3)

    def _get_attitude(self, env: Any) -> np.ndarray:
        """Get current vehicle attitude."""
        vehicle = self._get_vehicle(env)
        if vehicle is not None and hasattr(vehicle, 'attitude'):
            return vehicle.attitude
        return np.zeros(3)

    def _draw_target_marker_3d(
        self,
        ax: Axes3D,
        position: np.ndarray,
        color: Optional[str] = None,
        size: float = 200,
        marker: str = '*',
        label: str = 'Target'
    ) -> None:
        """Draw a target marker in 3D."""
        color = color or self.colors['target']
        ax.scatter(
            position[0], position[1], position[2],
            c=color, s=size, marker=marker,
            edgecolors='white', linewidths=2,
            label=label, zorder=10
        )

    def _draw_target_marker_2d(
        self,
        ax: plt.Axes,
        position: Tuple[float, float],
        color: Optional[str] = None,
        size: float = 200,
        marker: str = '*',
        label: str = 'Target'
    ) -> None:
        """Draw a target marker in 2D."""
        color = color or self.colors['target']
        ax.scatter(
            position[0], position[1],
            c=color, s=size, marker=marker,
            edgecolors='white', linewidths=2,
            label=label, zorder=10
        )

    def _draw_tolerance_sphere(
        self,
        ax: Axes3D,
        center: np.ndarray,
        radius: float,
        color: Optional[str] = None,
        alpha: float = 0.2,
        resolution: int = 15
    ) -> None:
        """Draw a tolerance sphere in 3D."""
        color = color or self.colors['tolerance']
        u = np.linspace(0, 2 * np.pi, resolution)
        v = np.linspace(0, np.pi, resolution // 2)
        x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color=color, alpha=alpha, shade=True)

    def _draw_tolerance_circle(
        self,
        ax: plt.Axes,
        center: Tuple[float, float],
        radius: float,
        color: Optional[str] = None,
        alpha: float = 0.3,
        fill: bool = True,
        label: Optional[str] = 'Tolerance'
    ) -> None:
        """Draw a tolerance circle in 2D."""
        from matplotlib.patches import Circle
        color = color or self.colors['tolerance']
        circle = Circle(
            center, radius,
            fill=fill,
            facecolor=color if fill else 'none',
            edgecolor=color,
            alpha=alpha,
            linestyle='--',
            linewidth=2,
            label=label
        )
        ax.add_patch(circle)

    def _draw_connection_line(
        self,
        ax: Any,
        start: np.ndarray,
        end: np.ndarray,
        color: str = 'gray',
        linestyle: str = '--',
        alpha: float = 0.5,
        is_3d: bool = True
    ) -> None:
        """Draw a connection line between two points."""
        if is_3d:
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                [start[2], end[2]],
                color=color, linestyle=linestyle, alpha=alpha
            )
        else:
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=color, linestyle=linestyle, alpha=alpha
            )

    def _format_info_text(self, info_dict: Dict[str, Any]) -> str:
        """Format info dictionary as text for display."""
        lines = []
        for key, value in info_dict.items():
            if isinstance(value, float):
                lines.append(f"{key}: {value:.3f}")
            elif isinstance(value, np.ndarray):
                lines.append(f"{key}: [{', '.join(f'{v:.2f}' for v in value)}]")
            else:
                lines.append(f"{key}: {value}")
        return '\n'.join(lines)

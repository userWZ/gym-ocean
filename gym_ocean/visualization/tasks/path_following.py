"""
Path Following Task Visualizer.

Visualizes path following task elements:
- Reference path with waypoints
- Cross-track error indicators
- Heading/pitch error arrows
- Path progress
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer


class PathFollowingVisualizer(TaskVisualizer):
    """
    Visualizer for path following task.

    Draws:
    - 3D/2D reference path with waypoints
    - Start and goal markers
    - Cross-track error visualization
    - Current path progress indicator
    """

    task_name = "path_following"

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.path_samples = self.config.get('path_samples', 200)

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """Draw path following elements in 3D."""
        path = self._get_path(env)
        if path is None:
            return

        # Draw reference path
        self._draw_path_3d(ax, path)

        # Draw waypoints
        self._draw_waypoints_3d(ax, path)

        # Draw start/goal markers
        self._draw_start_goal_3d(ax, path)

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw path following elements in top view (XY)."""
        path = self._get_path(env)
        if path is None:
            return

        # Draw reference path
        self._draw_path_2d(ax, path, view='xy')

        # Draw waypoints
        self._draw_waypoints_2d(ax, path, view='xy')

        # Draw cross-track error if available
        if hasattr(env, 'path_follower') and env.path_follower is not None:
            self._draw_cross_track_error(ax, env, view='xy')

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw path following elements in side view (XZ)."""
        path = self._get_path(env)
        if path is None:
            return

        # Draw reference path
        self._draw_path_2d(ax, path, view='xz')

        # Draw waypoints
        self._draw_waypoints_2d(ax, path, view='xz')

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw path following info panel."""
        ax.axis('off')

        info_lines = [
            "Path Following Task",
            "=" * 25,
        ]

        path = self._get_path(env)
        if path is not None:
            if hasattr(path, 'length'):
                info_lines.append(f"Path Length: {path.length:.1f} m")
            if hasattr(path, 'waypoints'):
                info_lines.append(f"Waypoints: {len(path.waypoints)}")

        # Task info
        task = self._get_task(env)
        if task is not None:
            info_lines.append(f"Max CTE: {task.max_cross_track_error:.1f} m")

        # Current state
        if hasattr(env, 'path_follower') and env.path_follower is not None:
            pf = env.path_follower
            info_lines.append("-" * 25)
            info_lines.append("Current State:")
            if hasattr(pf, 'cross_track_error'):
                info_lines.append(f"  Cross-track: {pf.cross_track_error:.2f} m")
            if hasattr(pf, 'heading_error'):
                info_lines.append(f"  Heading err: {np.rad2deg(pf.heading_error):.1f}°")
            if hasattr(pf, 'progress'):
                info_lines.append(f"  Progress: {pf.progress:.1f} m")

        info_text = "\n".join(info_lines)
        ax.text(
            0.05, 0.95, info_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    def draw_metrics(
        self,
        ax: plt.Axes,
        env: Any,
        history: Dict[str, np.ndarray],
        **kwargs
    ) -> None:
        """Draw path following specific metrics."""
        if 'errors' not in history or len(history['errors']) < 2:
            return

        times = history.get('time', np.arange(len(history['errors'])))
        errors = history['errors']

        # Cross-track error
        ax.plot(times, errors[:, 0], 'r-', linewidth=1.5, label='Cross-track [m]')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.fill_between(times, 0, errors[:, 0], alpha=0.2, color='r')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Cross-track Error [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """Get path following task info."""
        info = super().get_task_info(env)

        path = self._get_path(env)
        if path is not None:
            if hasattr(path, 'length'):
                info['path_length'] = path.length
            if hasattr(path, 'waypoints'):
                info['num_waypoints'] = len(path.waypoints)

        if hasattr(env, 'path_follower') and env.path_follower is not None:
            pf = env.path_follower
            if hasattr(pf, 'cross_track_error'):
                info['cross_track_error'] = pf.cross_track_error
            if hasattr(pf, 'progress'):
                info['progress'] = pf.progress

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """Get bounds from path."""
        path = self._get_path(env)
        if path is None or not hasattr(path, 'waypoints'):
            return None

        wps = np.asarray(path.waypoints)
        margin = 20

        return {
            'x': (wps[:, 0].min() - margin, wps[:, 0].max() + margin),
            'y': (wps[:, 1].min() - margin, wps[:, 1].max() + margin),
            'z': (wps[:, 2].min() - 10, 10),
        }

    # =========================================================================
    # Private helper methods
    # =========================================================================

    def _get_path(self, env: Any) -> Optional[Any]:
        """Get path from environment."""
        return getattr(env, 'path', None)

    def _draw_path_3d(self, ax: Axes3D, path: Any) -> None:
        """Draw path in 3D."""
        if not hasattr(path, 'length') or not callable(path):
            return

        try:
            u_vals = np.linspace(0, path.length, self.path_samples)
            points = np.array([path(u) for u in u_vals])
            ax.plot3D(
                points[:, 0], points[:, 1], points[:, 2],
                color=self.colors['path'],
                linestyle='--',
                linewidth=2,
                alpha=0.7,
                label='Reference Path'
            )
        except Exception:
            pass

    def _draw_path_2d(self, ax: plt.Axes, path: Any, view: str = 'xy') -> None:
        """Draw path in 2D."""
        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)

        if hasattr(path, 'length') and callable(path):
            try:
                u_vals = np.linspace(0, path.length, self.path_samples)
                points = np.array([path(u) for u in u_vals])
                ax.plot(
                    points[:, idx1], points[:, idx2],
                    color=self.colors['path'],
                    linestyle='--',
                    linewidth=2,
                    alpha=0.7,
                    label='Reference Path'
                )
            except Exception:
                pass

    def _draw_waypoints_3d(self, ax: Axes3D, path: Any) -> None:
        """Draw waypoints in 3D."""
        if not hasattr(path, 'waypoints'):
            return

        wps = np.asarray(path.waypoints)
        ax.scatter3D(
            wps[:, 0], wps[:, 1], wps[:, 2],
            color=self.colors['path'],
            s=50,
            marker='^',
            alpha=0.8,
            edgecolors='white',
            linewidths=1
        )

    def _draw_waypoints_2d(self, ax: plt.Axes, path: Any, view: str = 'xy') -> None:
        """Draw waypoints in 2D."""
        if not hasattr(path, 'waypoints'):
            return

        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)
        wps = np.asarray(path.waypoints)
        ax.scatter(
            wps[:, idx1], wps[:, idx2],
            color=self.colors['path'],
            s=50,
            marker='^',
            alpha=0.8
        )

    def _draw_start_goal_3d(self, ax: Axes3D, path: Any) -> None:
        """Draw start and goal markers in 3D."""
        if not hasattr(path, 'waypoints') or len(path.waypoints) < 2:
            return

        wps = np.asarray(path.waypoints)

        # Start marker
        ax.scatter(
            wps[0, 0], wps[0, 1], wps[0, 2],
            c='#22c55e', s=150, marker='o',
            edgecolors='white', linewidths=2,
            label='Start', zorder=10
        )

        # Goal marker
        ax.scatter(
            wps[-1, 0], wps[-1, 1], wps[-1, 2],
            c='#ef4444', s=150, marker='s',
            edgecolors='white', linewidths=2,
            label='Goal', zorder=10
        )

    def _draw_cross_track_error(
        self,
        ax: plt.Axes,
        env: Any,
        view: str = 'xy'
    ) -> None:
        """Draw cross-track error indicator."""
        pf = env.path_follower
        vehicle = self._get_vehicle(env)

        if vehicle is None or not hasattr(pf, 'cross_track_error'):
            return

        pos = vehicle.position
        cte = pf.cross_track_error

        # Get perpendicular direction (simplified)
        if hasattr(pf, 'path_tangent'):
            tangent = pf.path_tangent
            normal = np.array([-tangent[1], tangent[0], 0])
        else:
            # Default: perpendicular in XY plane based on heading
            heading = vehicle.heading if hasattr(vehicle, 'heading') else 0
            normal = np.array([-np.sin(heading), np.cos(heading), 0])

        # Draw error line
        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)
        error_end = pos + cte * normal

        ax.plot(
            [pos[idx1], error_end[idx1]],
            [pos[idx2], error_end[idx2]],
            'r-', linewidth=2, alpha=0.7
        )

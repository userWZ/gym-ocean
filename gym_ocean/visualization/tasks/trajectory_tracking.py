"""
Trajectory Tracking Task Visualizer.

Visualizes trajectory tracking task elements:
- Time-parameterized reference trajectory
- Desired vs actual position
- Position/velocity error indicators
- Time progress visualization
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer


class TrajectoryTrackingVisualizer(TaskVisualizer):
    """
    Visualizer for trajectory tracking task.

    Draws:
    - Time-parameterized trajectory path
    - Current desired position (moving target)
    - Waypoints with time annotations
    - Position error indicator
    - Time progress bar
    """

    task_name = "trajectory_tracking"

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.trajectory_samples = self.config.get('trajectory_samples', 200)
        self.show_time_labels = self.config.get('show_time_labels', True)

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """Draw trajectory tracking elements in 3D."""
        trajectory = self._get_trajectory(env)
        if trajectory is None:
            return

        # Draw full trajectory path
        self._draw_trajectory_3d(ax, trajectory)

        # Draw waypoints with time labels
        self._draw_waypoints_3d(ax, trajectory)

        # Draw current desired position (moving target)
        current_time = self._get_current_time(env)
        if current_time is not None:
            desired_pos = trajectory.position(current_time)
            ax.scatter(
                desired_pos[0], desired_pos[1], desired_pos[2],
                c='#f59e0b', s=150, marker='o',
                edgecolors='white', linewidths=2,
                label='Desired Position', zorder=10
            )

            # Draw connection line from vehicle to desired position
            vehicle = self._get_vehicle(env)
            if vehicle is not None:
                pos = vehicle.position
                ax.plot(
                    [pos[0], desired_pos[0]],
                    [pos[1], desired_pos[1]],
                    [pos[2], desired_pos[2]],
                    'r--', linewidth=2, alpha=0.7
                )

                # Position error text
                error = np.linalg.norm(pos - desired_pos)
                ax.text(
                    pos[0], pos[1], pos[2] + 2,
                    f'{error:.2f}m',
                    fontsize=8, color='red',
                    ha='center'
                )

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw trajectory tracking elements in top view (XY)."""
        trajectory = self._get_trajectory(env)
        if trajectory is None:
            return

        # Draw full trajectory
        self._draw_trajectory_2d(ax, trajectory, view='xy')

        # Draw waypoints
        self._draw_waypoints_2d(ax, trajectory, view='xy')

        # Draw current desired position
        current_time = self._get_current_time(env)
        if current_time is not None:
            desired_pos = trajectory.position(current_time)
            ax.scatter(
                desired_pos[0], desired_pos[1],
                c='#f59e0b', s=150, marker='o',
                edgecolors='white', linewidths=2,
                label='Desired Position', zorder=10
            )

            # Draw connection to vehicle
            vehicle = self._get_vehicle(env)
            if vehicle is not None:
                pos = vehicle.position
                ax.plot(
                    [pos[0], desired_pos[0]],
                    [pos[1], desired_pos[1]],
                    'r--', linewidth=2, alpha=0.7
                )

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw trajectory tracking elements in side view (XZ)."""
        trajectory = self._get_trajectory(env)
        if trajectory is None:
            return

        # Draw full trajectory in XZ
        self._draw_trajectory_2d(ax, trajectory, view='xz')

        # Draw waypoints
        self._draw_waypoints_2d(ax, trajectory, view='xz')

        # Draw current desired position
        current_time = self._get_current_time(env)
        if current_time is not None:
            desired_pos = trajectory.position(current_time)
            ax.scatter(
                desired_pos[0], desired_pos[2],
                c='#f59e0b', s=150, marker='o',
                edgecolors='white', linewidths=2,
                label='Desired Position', zorder=10
            )

            # Draw connection to vehicle
            vehicle = self._get_vehicle(env)
            if vehicle is not None:
                pos = vehicle.position
                ax.plot(
                    [pos[0], desired_pos[0]],
                    [pos[2], desired_pos[2]],
                    'r--', linewidth=2, alpha=0.7
                )

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw trajectory tracking info panel."""
        ax.axis('off')

        info_lines = [
            "Trajectory Tracking",
            "=" * 25,
        ]

        trajectory = self._get_trajectory(env)
        if trajectory is not None:
            info_lines.append(f"Duration: {trajectory.duration:.1f} s")
            if hasattr(trajectory, 'waypoints'):
                info_lines.append(f"Waypoints: {len(trajectory.waypoints)}")

        task = self._get_task(env)
        if task is not None:
            max_error = getattr(task, 'max_position_error', 10.0)
            info_lines.append(f"Max Error: {max_error:.1f} m")

        # Current state
        current_time = self._get_current_time(env)
        if current_time is not None and trajectory is not None:
            info_lines.append("-" * 25)
            info_lines.append("Current State:")
            info_lines.append(f"  Time: {current_time:.1f} s")

            progress = current_time / trajectory.duration if trajectory.duration > 0 else 0
            info_lines.append(f"  Progress: {progress:.1%}")

            # Position error
            vehicle = self._get_vehicle(env)
            if vehicle is not None:
                desired_pos = trajectory.position(current_time)
                error = np.linalg.norm(vehicle.position - desired_pos)
                info_lines.append(f"  Position Error: {error:.3f} m")

                # Velocity error
                if hasattr(env, 'trajectory_tracker'):
                    tracker = env.trajectory_tracker
                    if hasattr(tracker, 'velocity_error'):
                        vel_error = np.linalg.norm(tracker.velocity_error)
                        info_lines.append(f"  Velocity Error: {vel_error:.3f} m/s")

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
        """Draw trajectory tracking specific metrics."""
        trajectory = self._get_trajectory(env)
        if trajectory is None:
            return

        if 'position' not in history or len(history['position']) < 2:
            return

        times = history.get('time', np.arange(len(history['position'])))
        positions = history['position']

        # Calculate position error over time
        errors = []
        for i, t in enumerate(times):
            if t <= trajectory.end_time:
                desired = trajectory.position(t)
                error = np.linalg.norm(positions[i] - desired)
            else:
                error = 0.0
            errors.append(error)

        errors = np.array(errors)

        # Plot position error
        ax.plot(times, errors, 'r-', linewidth=1.5, label='Position Error')

        # Draw max error line
        task = self._get_task(env)
        if task is not None:
            max_error = getattr(task, 'max_position_error', 10.0)
            ax.axhline(y=max_error, color='red', linestyle='--', alpha=0.5, label='Max Error')

        # Fill under/over threshold
        ax.fill_between(times, 0, errors, alpha=0.2, color='blue')

        # Mark trajectory end time
        if trajectory.end_time <= times[-1]:
            ax.axvline(x=trajectory.end_time, color='green', linestyle=':', alpha=0.7, label='Traj End')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Position Error [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Trajectory Tracking Error')

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """Get trajectory tracking task info."""
        info = super().get_task_info(env)

        trajectory = self._get_trajectory(env)
        if trajectory is not None:
            info['trajectory_duration'] = trajectory.duration
            if hasattr(trajectory, 'waypoints'):
                info['num_waypoints'] = len(trajectory.waypoints)

        current_time = self._get_current_time(env)
        if current_time is not None:
            info['current_time'] = current_time
            if trajectory is not None:
                info['time_progress'] = current_time / trajectory.duration if trajectory.duration > 0 else 0

        if hasattr(env, 'trajectory_tracker'):
            tracker = env.trajectory_tracker
            if hasattr(tracker, 'position_error'):
                info['position_error'] = np.linalg.norm(tracker.position_error)
            if hasattr(tracker, 'velocity_error'):
                info['velocity_error'] = np.linalg.norm(tracker.velocity_error)

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """Get bounds from trajectory."""
        trajectory = self._get_trajectory(env)
        if trajectory is None or not hasattr(trajectory, 'waypoints'):
            return None

        wps = np.asarray(trajectory.waypoints)
        margin = 20

        return {
            'x': (wps[:, 0].min() - margin, wps[:, 0].max() + margin),
            'y': (wps[:, 1].min() - margin, wps[:, 1].max() + margin),
            'z': (wps[:, 2].min() - 10, 10),
        }

    # =========================================================================
    # Private helper methods
    # =========================================================================

    def _get_trajectory(self, env: Any) -> Optional[Any]:
        """Get trajectory from environment."""
        return getattr(env, 'trajectory', None)

    def _get_current_time(self, env: Any) -> Optional[float]:
        """Get current simulation time."""
        if hasattr(env, 'sim_time'):
            return env.sim_time
        if hasattr(env, 'current_time'):
            return env.current_time
        if hasattr(env, 'time'):
            return env.time
        return None

    def _draw_trajectory_3d(self, ax: Axes3D, trajectory: Any) -> None:
        """Draw trajectory in 3D."""
        if not hasattr(trajectory, 'duration'):
            return

        try:
            t_vals = np.linspace(0, trajectory.duration, self.trajectory_samples)
            points = np.array([trajectory.position(t) for t in t_vals])
            ax.plot3D(
                points[:, 0], points[:, 1], points[:, 2],
                color=self.colors['path'],
                linestyle='--',
                linewidth=2,
                alpha=0.7,
                label='Reference Trajectory'
            )
        except Exception:
            pass

    def _draw_trajectory_2d(self, ax: plt.Axes, trajectory: Any, view: str = 'xy') -> None:
        """Draw trajectory in 2D."""
        if not hasattr(trajectory, 'duration'):
            return

        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)

        try:
            t_vals = np.linspace(0, trajectory.duration, self.trajectory_samples)
            points = np.array([trajectory.position(t) for t in t_vals])
            ax.plot(
                points[:, idx1], points[:, idx2],
                color=self.colors['path'],
                linestyle='--',
                linewidth=2,
                alpha=0.7,
                label='Reference Trajectory'
            )
        except Exception:
            pass

    def _draw_waypoints_3d(self, ax: Axes3D, trajectory: Any) -> None:
        """Draw waypoints with time labels in 3D."""
        if not hasattr(trajectory, 'waypoints'):
            return

        wps = np.asarray(trajectory.waypoints)
        timing = getattr(trajectory, 'timing', None)

        # Draw waypoint markers
        ax.scatter3D(
            wps[:, 0], wps[:, 1], wps[:, 2],
            color=self.colors['path'],
            s=50,
            marker='^',
            alpha=0.8,
            edgecolors='white',
            linewidths=1
        )

        # Add time labels if available
        if timing is not None and self.show_time_labels:
            for i, (wp, t) in enumerate(zip(wps, timing)):
                ax.text(
                    wp[0], wp[1], wp[2] + 1,
                    f't={t:.0f}s',
                    fontsize=7, color='gray',
                    ha='center'
                )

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

    def _draw_waypoints_2d(self, ax: plt.Axes, trajectory: Any, view: str = 'xy') -> None:
        """Draw waypoints with time labels in 2D."""
        if not hasattr(trajectory, 'waypoints'):
            return

        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)
        wps = np.asarray(trajectory.waypoints)
        timing = getattr(trajectory, 'timing', None)

        # Draw waypoint markers
        ax.scatter(
            wps[:, idx1], wps[:, idx2],
            color=self.colors['path'],
            s=50,
            marker='^',
            alpha=0.8
        )

        # Add time labels
        if timing is not None and self.show_time_labels:
            for i, (wp, t) in enumerate(zip(wps, timing)):
                ax.annotate(
                    f't={t:.0f}s',
                    (wp[idx1], wp[idx2]),
                    textcoords='offset points',
                    xytext=(5, 5),
                    fontsize=7,
                    color='gray'
                )

        # Start marker
        ax.scatter(
            wps[0, idx1], wps[0, idx2],
            c='#22c55e', s=150, marker='o',
            edgecolors='white', linewidths=2,
            label='Start', zorder=10
        )

        # Goal marker
        ax.scatter(
            wps[-1, idx1], wps[-1, idx2],
            c='#ef4444', s=150, marker='s',
            edgecolors='white', linewidths=2,
            label='Goal', zorder=10
        )

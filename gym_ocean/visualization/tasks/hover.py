"""
Hover (Station-Keeping) Task Visualizer.

Visualizes hover task elements:
- Target position marker
- Position tolerance sphere/circle
- Stability progress indicator
- Position error over time
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer


class HoverVisualizer(TaskVisualizer):
    """
    Visualizer for hover (station-keeping) task.

    Draws:
    - Target position marker (star)
    - Tolerance sphere (3D) / circle (2D)
    - Connection line from vehicle to target
    - Stability progress indicator
    """

    task_name = "hover"

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """Draw hover elements in 3D."""
        task = self._get_task(env)
        if task is None or not hasattr(task, 'target_position'):
            return

        target = task.target_position
        if target is None:
            return

        tolerance = getattr(task, 'position_tolerance', 1.0)

        # Draw target marker
        self._draw_target_marker_3d(ax, target, label='Target Position')

        # Draw tolerance sphere
        self._draw_tolerance_sphere(ax, target, tolerance)

        # Draw connection line from vehicle to target
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position
            self._draw_connection_line(ax, pos, target, is_3d=True)

            # Draw position error as text near vehicle
            error = np.linalg.norm(pos - target)
            ax.text(
                pos[0], pos[1], pos[2] + 2,
                f'{error:.2f}m',
                fontsize=8, color='red',
                ha='center'
            )

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw hover elements in top view (XY)."""
        task = self._get_task(env)
        if task is None or not hasattr(task, 'target_position'):
            return

        target = task.target_position
        if target is None:
            return

        tolerance = getattr(task, 'position_tolerance', 1.0)

        # Draw target marker
        self._draw_target_marker_2d(ax, (target[0], target[1]), label='Target')

        # Draw tolerance circle
        self._draw_tolerance_circle(ax, (target[0], target[1]), tolerance)

        # Draw max error boundary
        max_error = getattr(task, 'max_position_error', 20.0)
        self._draw_tolerance_circle(
            ax, (target[0], target[1]), max_error,
            color=self.colors['warning'],
            alpha=0.1,
            fill=True,
            label='Max Error Bound'
        )

        # Draw connection line from vehicle to target
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position
            self._draw_connection_line(
                ax, pos[:2], target[:2],
                is_3d=False
            )

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw hover elements in side view (XZ)."""
        task = self._get_task(env)
        if task is None or not hasattr(task, 'target_position'):
            return

        target = task.target_position
        if target is None:
            return

        tolerance = getattr(task, 'position_tolerance', 1.0)

        # Draw target marker (X, Z)
        ax.scatter(
            target[0], target[2],
            c=self.colors['target'],
            s=200, marker='*',
            edgecolors='white', linewidths=2,
            label='Target', zorder=10
        )

        # Draw tolerance circle in XZ
        self._draw_tolerance_circle(ax, (target[0], target[2]), tolerance)

        # Draw connection line
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position
            ax.plot(
                [pos[0], target[0]],
                [pos[2], target[2]],
                'r--', alpha=0.5
            )

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw hover task info panel."""
        ax.axis('off')

        info_lines = [
            "Hover Task",
            "=" * 25,
        ]

        task = self._get_task(env)
        if task is not None:
            target = getattr(task, 'target_position', None)
            if target is not None:
                info_lines.append(f"Target: [{target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}]")

            tolerance = getattr(task, 'position_tolerance', 1.0)
            info_lines.append(f"Tolerance: {tolerance:.2f} m")

            hold_duration = getattr(task, 'hold_duration', 100)
            info_lines.append(f"Hold Duration: {hold_duration} steps")

            info_lines.append("-" * 25)
            info_lines.append("Current State:")

            # Position error
            vehicle = self._get_vehicle(env)
            if vehicle is not None and target is not None:
                pos = vehicle.position
                error = np.linalg.norm(pos - target)
                info_lines.append(f"  Position Error: {error:.3f} m")
                info_lines.append(f"  In Tolerance: {'Yes' if error <= tolerance else 'No'}")

            # Stability progress
            stable_steps = getattr(task, 'consecutive_stable_steps', 0)
            progress = min(stable_steps / hold_duration, 1.0) if hold_duration > 0 else 0
            info_lines.append(f"  Stable Steps: {stable_steps}/{hold_duration}")
            info_lines.append(f"  Progress: {progress:.1%}")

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
        """Draw hover-specific metrics (position error over time)."""
        task = self._get_task(env)
        if task is None or not hasattr(task, 'target_position'):
            return

        target = task.target_position
        if target is None:
            return

        if 'position' not in history or len(history['position']) < 2:
            return

        times = history.get('time', np.arange(len(history['position'])))
        positions = history['position']

        # Calculate position error over time
        errors = np.linalg.norm(positions - target, axis=1)

        ax.plot(times, errors, 'r-', linewidth=1.5, label='Position Error')

        # Draw tolerance line
        tolerance = getattr(task, 'position_tolerance', 1.0)
        ax.axhline(y=tolerance, color='green', linestyle='--', alpha=0.7, label='Tolerance')

        ax.fill_between(
            times, 0, errors,
            where=errors <= tolerance,
            color='green', alpha=0.2
        )
        ax.fill_between(
            times, 0, errors,
            where=errors > tolerance,
            color='red', alpha=0.2
        )

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Position Error [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Hover Position Error')

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """Get hover task info."""
        info = super().get_task_info(env)

        task = self._get_task(env)
        if task is not None:
            target = getattr(task, 'target_position', None)
            if target is not None:
                info['target_position'] = target.tolist()

                vehicle = self._get_vehicle(env)
                if vehicle is not None:
                    error = np.linalg.norm(vehicle.position - target)
                    info['position_error'] = error

            info['tolerance'] = getattr(task, 'position_tolerance', 1.0)
            info['stable_steps'] = getattr(task, 'consecutive_stable_steps', 0)
            info['hold_duration'] = getattr(task, 'hold_duration', 100)

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """Get bounds centered on target position."""
        task = self._get_task(env)
        if task is None or not hasattr(task, 'target_position'):
            return None

        target = task.target_position
        if target is None:
            return None

        max_error = getattr(task, 'max_position_error', 20.0)
        margin = max_error + 10

        return {
            'x': (target[0] - margin, target[0] + margin),
            'y': (target[1] - margin, target[1] + margin),
            'z': (target[2] - margin, 10),
        }

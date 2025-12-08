"""
Docking Task Visualizer.

Visualizes docking task elements:
- Docking station/target position
- Approach corridor
- Alignment indicators
- Docking zone sphere/circle
- Phase indicators (approach, alignment, docking)
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer


class DockingVisualizer(TaskVisualizer):
    """
    Visualizer for docking task.

    Draws:
    - Docking station marker
    - Docking zone (acceptance radius)
    - Approach corridor
    - Alignment angle indicator
    - Phase-based color coding
    """

    task_name = "docking"

    # Phase-specific colors
    PHASE_COLORS = {
        'approach': '#3b82f6',    # Blue
        'alignment': '#f59e0b',   # Orange
        'docking': '#22c55e',     # Green
    }

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.show_approach_corridor = self.config.get('show_approach_corridor', True)
        self.approach_corridor_length = self.config.get('approach_corridor_length', 30.0)

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """Draw docking elements in 3D."""
        task = self._get_task(env)
        if task is None:
            return

        docking_pos = getattr(task, 'docking_position', None)
        if docking_pos is None:
            return

        docking_threshold = getattr(task, 'docking_distance_threshold', 1.0)
        alignment_threshold = getattr(task, 'alignment_threshold', np.deg2rad(10))
        phase = getattr(task, 'approach_phase', 'approach')

        # Draw docking station marker (cube shape)
        self._draw_docking_station_3d(ax, docking_pos, phase)

        # Draw docking zone sphere
        self._draw_tolerance_sphere(
            ax, docking_pos, docking_threshold,
            color=self.PHASE_COLORS.get(phase, '#22c55e'),
            alpha=0.2
        )

        # Draw approach corridor if vehicle is present
        vehicle = self._get_vehicle(env)
        if vehicle is not None and self.show_approach_corridor:
            self._draw_approach_corridor_3d(ax, docking_pos, vehicle.position)

            # Draw connection line
            pos = vehicle.position
            ax.plot(
                [pos[0], docking_pos[0]],
                [pos[1], docking_pos[1]],
                [pos[2], docking_pos[2]],
                color=self.PHASE_COLORS.get(phase, 'gray'),
                linestyle='--',
                linewidth=2,
                alpha=0.7
            )

            # Distance and alignment text
            distance = np.linalg.norm(pos - docking_pos)
            ax.text(
                pos[0], pos[1], pos[2] + 2,
                f'{distance:.1f}m',
                fontsize=8, color='red',
                ha='center'
            )

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw docking elements in top view (XY)."""
        task = self._get_task(env)
        if task is None:
            return

        docking_pos = getattr(task, 'docking_position', None)
        if docking_pos is None:
            return

        docking_threshold = getattr(task, 'docking_distance_threshold', 1.0)
        alignment_threshold = getattr(task, 'alignment_threshold', np.deg2rad(10))
        max_distance = getattr(task, 'max_distance', 50.0)
        phase = getattr(task, 'approach_phase', 'approach')

        # Draw max distance boundary
        self._draw_tolerance_circle(
            ax, (docking_pos[0], docking_pos[1]), max_distance,
            color=self.colors['warning'],
            alpha=0.1,
            fill=True,
            label='Max Distance'
        )

        # Draw docking zone
        self._draw_tolerance_circle(
            ax, (docking_pos[0], docking_pos[1]), docking_threshold,
            color=self.PHASE_COLORS.get(phase, '#22c55e'),
            alpha=0.3,
            fill=True,
            label='Docking Zone'
        )

        # Draw docking station marker
        ax.scatter(
            docking_pos[0], docking_pos[1],
            c=self.PHASE_COLORS.get(phase, '#ef4444'),
            s=300, marker='s',
            edgecolors='white', linewidths=3,
            label='Docking Station', zorder=10
        )

        # Draw approach corridor and alignment indicator
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position

            # Connection line
            ax.plot(
                [pos[0], docking_pos[0]],
                [pos[1], docking_pos[1]],
                color=self.PHASE_COLORS.get(phase, 'gray'),
                linestyle='--',
                linewidth=2,
                alpha=0.7
            )

            # Draw alignment wedge (showing acceptable alignment angle)
            self._draw_alignment_wedge(
                ax, docking_pos[:2], pos[:2],
                alignment_threshold, phase
            )

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw docking elements in side view (XZ)."""
        task = self._get_task(env)
        if task is None:
            return

        docking_pos = getattr(task, 'docking_position', None)
        if docking_pos is None:
            return

        docking_threshold = getattr(task, 'docking_distance_threshold', 1.0)
        phase = getattr(task, 'approach_phase', 'approach')

        # Draw docking zone in XZ
        self._draw_tolerance_circle(
            ax, (docking_pos[0], docking_pos[2]), docking_threshold,
            color=self.PHASE_COLORS.get(phase, '#22c55e'),
            alpha=0.3,
            fill=True,
            label='Docking Zone'
        )

        # Draw docking station marker
        ax.scatter(
            docking_pos[0], docking_pos[2],
            c=self.PHASE_COLORS.get(phase, '#ef4444'),
            s=300, marker='s',
            edgecolors='white', linewidths=3,
            label='Docking Station', zorder=10
        )

        # Draw connection to vehicle
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position
            ax.plot(
                [pos[0], docking_pos[0]],
                [pos[2], docking_pos[2]],
                color=self.PHASE_COLORS.get(phase, 'gray'),
                linestyle='--',
                linewidth=2,
                alpha=0.7
            )

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw docking task info panel."""
        ax.axis('off')

        info_lines = [
            "Docking Task",
            "=" * 25,
        ]

        task = self._get_task(env)
        if task is not None:
            docking_pos = getattr(task, 'docking_position', None)
            if docking_pos is not None:
                info_lines.append(f"Target: [{docking_pos[0]:.1f}, {docking_pos[1]:.1f}, {docking_pos[2]:.1f}]")

            docking_threshold = getattr(task, 'docking_distance_threshold', 1.0)
            info_lines.append(f"Dock Distance: {docking_threshold:.2f} m")

            alignment_threshold = getattr(task, 'alignment_threshold', np.deg2rad(10))
            info_lines.append(f"Alignment: {np.rad2deg(alignment_threshold):.1f}°")

            max_distance = getattr(task, 'max_distance', 50.0)
            info_lines.append(f"Max Distance: {max_distance:.1f} m")

            info_lines.append("-" * 25)
            info_lines.append("Current State:")

            phase = getattr(task, 'approach_phase', 'approach')
            phase_color = {
                'approach': 'APPROACH',
                'alignment': 'ALIGNMENT',
                'docking': 'DOCKING'
            }
            info_lines.append(f"  Phase: {phase_color.get(phase, phase.upper())}")

            vehicle = self._get_vehicle(env)
            if vehicle is not None and docking_pos is not None:
                pos = vehicle.position
                distance = np.linalg.norm(pos - docking_pos)
                info_lines.append(f"  Distance: {distance:.3f} m")
                info_lines.append(f"  In Zone: {'Yes' if distance <= docking_threshold else 'No'}")

                # Alignment calculation
                direction_to_dock = docking_pos - pos
                direction_to_dock[2] = 0  # Horizontal alignment
                heading = vehicle.attitude[2] if hasattr(vehicle, 'attitude') else 0
                vehicle_heading = np.array([np.cos(heading), np.sin(heading), 0])
                direction_to_dock_norm = direction_to_dock / (np.linalg.norm(direction_to_dock[:2]) + 1e-6)
                alignment_error = np.arccos(np.clip(np.dot(vehicle_heading[:2], direction_to_dock_norm[:2]), -1, 1))
                info_lines.append(f"  Alignment: {np.rad2deg(alignment_error):.1f}°")
                info_lines.append(f"  Aligned: {'Yes' if alignment_error <= alignment_threshold else 'No'}")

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
        """Draw docking-specific metrics."""
        task = self._get_task(env)
        if task is None:
            return

        docking_pos = getattr(task, 'docking_position', None)
        if docking_pos is None:
            return

        if 'position' not in history or len(history['position']) < 2:
            return

        times = history.get('time', np.arange(len(history['position'])))
        positions = history['position']

        # Calculate distance over time
        distances = np.linalg.norm(positions - docking_pos, axis=1)

        ax.plot(times, distances, 'b-', linewidth=1.5, label='Distance to Dock')

        # Draw docking threshold line
        docking_threshold = getattr(task, 'docking_distance_threshold', 1.0)
        ax.axhline(y=docking_threshold, color='green', linestyle='--', alpha=0.7, label='Docking Threshold')

        # Fill under threshold
        ax.fill_between(
            times, 0, distances,
            where=distances <= docking_threshold,
            color='green', alpha=0.2
        )
        ax.fill_between(
            times, 0, distances,
            where=distances > docking_threshold,
            color='blue', alpha=0.1
        )

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Distance [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Docking Distance')

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """Get docking task info."""
        info = super().get_task_info(env)

        task = self._get_task(env)
        if task is not None:
            docking_pos = getattr(task, 'docking_position', None)
            if docking_pos is not None:
                info['docking_position'] = docking_pos.tolist()

                vehicle = self._get_vehicle(env)
                if vehicle is not None:
                    distance = np.linalg.norm(vehicle.position - docking_pos)
                    info['docking_distance'] = distance

            info['docking_threshold'] = getattr(task, 'docking_distance_threshold', 1.0)
            info['alignment_threshold'] = np.rad2deg(getattr(task, 'alignment_threshold', np.deg2rad(10)))
            info['approach_phase'] = getattr(task, 'approach_phase', 'approach')

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """Get bounds centered on docking position."""
        task = self._get_task(env)
        if task is None:
            return None

        docking_pos = getattr(task, 'docking_position', None)
        if docking_pos is None:
            return None

        max_distance = getattr(task, 'max_distance', 50.0)
        margin = max_distance + 10

        return {
            'x': (docking_pos[0] - margin, docking_pos[0] + margin),
            'y': (docking_pos[1] - margin, docking_pos[1] + margin),
            'z': (docking_pos[2] - margin, 10),
        }

    # =========================================================================
    # Private helper methods
    # =========================================================================

    def _draw_docking_station_3d(
        self,
        ax: Axes3D,
        position: np.ndarray,
        phase: str
    ) -> None:
        """Draw docking station marker in 3D."""
        color = self.PHASE_COLORS.get(phase, '#ef4444')

        # Draw main marker
        ax.scatter(
            position[0], position[1], position[2],
            c=color, s=300, marker='s',
            edgecolors='white', linewidths=3,
            label='Docking Station', zorder=10
        )

        # Draw orientation indicator (forward direction)
        arrow_length = 3.0
        ax.quiver(
            position[0], position[1], position[2],
            arrow_length, 0, 0,
            color=color, alpha=0.8,
            arrow_length_ratio=0.3
        )

    def _draw_approach_corridor_3d(
        self,
        ax: Axes3D,
        docking_pos: np.ndarray,
        vehicle_pos: np.ndarray
    ) -> None:
        """Draw approach corridor in 3D."""
        direction = vehicle_pos - docking_pos
        direction_norm = np.linalg.norm(direction)

        if direction_norm < 1e-6:
            return

        # Normalize direction
        direction = direction / direction_norm

        # Draw corridor line
        corridor_start = docking_pos
        corridor_end = docking_pos + direction * min(self.approach_corridor_length, direction_norm)

        ax.plot(
            [corridor_start[0], corridor_end[0]],
            [corridor_start[1], corridor_end[1]],
            [corridor_start[2], corridor_end[2]],
            'g--', linewidth=1, alpha=0.5
        )

    def _draw_alignment_wedge(
        self,
        ax: plt.Axes,
        docking_pos: np.ndarray,
        vehicle_pos: np.ndarray,
        alignment_threshold: float,
        phase: str
    ) -> None:
        """Draw alignment acceptance wedge in 2D."""
        # Direction from docking station to vehicle
        direction = vehicle_pos - docking_pos
        angle = np.arctan2(direction[1], direction[0])

        # Convert to degrees for matplotlib
        angle_deg = np.rad2deg(angle)
        half_angle = np.rad2deg(alignment_threshold)

        # Create wedge patch
        wedge_radius = min(np.linalg.norm(direction), 15.0)
        wedge = Wedge(
            (docking_pos[0], docking_pos[1]),
            wedge_radius,
            angle_deg - half_angle,
            angle_deg + half_angle,
            facecolor=self.PHASE_COLORS.get(phase, '#22c55e'),
            edgecolor='none',
            alpha=0.15
        )
        ax.add_patch(wedge)

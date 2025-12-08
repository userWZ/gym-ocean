"""
Area Coverage Task Visualizer.

Visualizes area coverage task elements:
- Coverage grid (heatmap of covered/uncovered areas)
- Task bounds
- Sensor footprint
- Coverage progress
- Direction to nearest uncovered area
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D

from .base import TaskVisualizer


class AreaCoverageVisualizer(TaskVisualizer):
    """
    Visualizer for area coverage task.

    Draws:
    - Coverage grid with heatmap coloring
    - Task bounds rectangle
    - Sensor footprint circle
    - Coverage progress indicator
    - Direction arrow to nearest uncovered area
    - Obstacle cells
    """

    task_name = "area_coverage"

    # Custom colormap for coverage
    COVERAGE_CMAP = LinearSegmentedColormap.from_list(
        'coverage',
        [(0.0, '#fee2e2'),    # Light red - uncovered
         (0.5, '#fef3c7'),    # Light yellow - partial
         (1.0, '#bbf7d0')],   # Light green - covered
        N=256
    )

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.show_sensor_footprint = self.config.get('show_sensor_footprint', True)
        self.show_uncovered_direction = self.config.get('show_uncovered_direction', True)
        self.show_visit_counts = self.config.get('show_visit_counts', False)

    def draw_3d(self, ax: Axes3D, env: Any, **kwargs) -> None:
        """Draw area coverage elements in 3D."""
        task = self._get_task(env)
        if task is None:
            return

        coverage_map = getattr(task, 'coverage_map', None)
        if coverage_map is None:
            return

        bounds = getattr(task, 'bounds', (0, 100, 0, 100))
        x_min, x_max, y_min, y_max = bounds

        # Draw coverage map as 3D surface at z=0 (water surface level)
        self._draw_coverage_surface_3d(ax, coverage_map, bounds)

        # Draw task bounds as 3D box outline
        self._draw_bounds_3d(ax, bounds)

        # Draw sensor footprint under vehicle
        vehicle = self._get_vehicle(env)
        if vehicle is not None and self.show_sensor_footprint:
            pos = vehicle.position
            sensor_radius = coverage_map.get_sensor_radius(pos)
            self._draw_sensor_footprint_3d(ax, pos, sensor_radius)

    def draw_top_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw area coverage elements in top view (XY)."""
        task = self._get_task(env)
        if task is None:
            return

        coverage_map = getattr(task, 'coverage_map', None)
        if coverage_map is None:
            return

        bounds = getattr(task, 'bounds', (0, 100, 0, 100))

        # Draw coverage grid heatmap
        self._draw_coverage_grid(ax, coverage_map, bounds)

        # Draw task bounds
        self._draw_bounds_2d(ax, bounds)

        # Draw vehicle and sensor footprint
        vehicle = self._get_vehicle(env)
        if vehicle is not None:
            pos = vehicle.position

            # Sensor footprint
            if self.show_sensor_footprint:
                sensor_radius = coverage_map.get_sensor_radius(pos)
                circle = Circle(
                    (pos[0], pos[1]), sensor_radius,
                    fill=False,
                    edgecolor=self.colors['vehicle'],
                    linewidth=2,
                    linestyle='--',
                    alpha=0.7,
                    label='Sensor Range'
                )
                ax.add_patch(circle)

            # Direction to nearest uncovered
            if self.show_uncovered_direction:
                nearest = coverage_map.get_nearest_uncovered(pos)
                if nearest is not None:
                    ax.annotate(
                        '', xy=(nearest[0], nearest[1]),
                        xytext=(pos[0], pos[1]),
                        arrowprops=dict(
                            arrowstyle='->',
                            color='red',
                            lw=2,
                            alpha=0.6
                        )
                    )
                    # Mark nearest uncovered
                    ax.scatter(
                        nearest[0], nearest[1],
                        c='red', s=100, marker='x',
                        linewidths=2, alpha=0.7
                    )

    def draw_side_view(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw area coverage elements in side view (XZ)."""
        task = self._get_task(env)
        if task is None:
            return

        bounds = getattr(task, 'bounds', (0, 100, 0, 100))
        x_min, x_max, y_min, y_max = bounds

        # Draw task bounds in XZ projection
        ax.axvline(x=x_min, color=self.colors['bounds'], linestyle='--', alpha=0.5)
        ax.axvline(x=x_max, color=self.colors['bounds'], linestyle='--', alpha=0.5)

        # Draw coverage zone as shaded rectangle
        ax.fill_between(
            [x_min, x_max], [-50, -50], [0, 0],
            color=self.colors['covered'],
            alpha=0.1,
            label='Coverage Zone'
        )

        # Draw sensor cone under vehicle
        vehicle = self._get_vehicle(env)
        if vehicle is not None and self.show_sensor_footprint:
            pos = vehicle.position
            coverage_map = getattr(task, 'coverage_map', None)
            if coverage_map is not None:
                sensor_radius = coverage_map.get_sensor_radius(pos)
                # Draw sensor cone in XZ
                cone_depth = 10  # Simplified cone depth
                ax.fill(
                    [pos[0] - sensor_radius, pos[0], pos[0] + sensor_radius],
                    [0, pos[2], 0],
                    color=self.colors['vehicle'],
                    alpha=0.2
                )

    def draw_info_panel(self, ax: plt.Axes, env: Any, **kwargs) -> None:
        """Draw area coverage task info panel."""
        ax.axis('off')

        info_lines = [
            "Area Coverage Task",
            "=" * 25,
        ]

        task = self._get_task(env)
        if task is not None:
            bounds = getattr(task, 'bounds', (0, 100, 0, 100))
            info_lines.append(f"Bounds: ({bounds[0]:.0f}, {bounds[1]:.0f}) x ({bounds[2]:.0f}, {bounds[3]:.0f})")

            resolution = getattr(task, 'resolution', 5.0)
            info_lines.append(f"Resolution: {resolution:.1f} m")

            sensor_radius = getattr(task, 'sensor_radius', 10.0)
            info_lines.append(f"Sensor Radius: {sensor_radius:.1f} m")

            target_coverage = getattr(task, 'target_coverage', 0.95)
            info_lines.append(f"Target: {target_coverage:.0%}")

            coverage_map = getattr(task, 'coverage_map', None)
            if coverage_map is not None:
                stats = coverage_map.get_statistics()
                info_lines.append("-" * 25)
                info_lines.append("Current State:")
                info_lines.append(f"  Coverage: {stats['coverage_rate']:.1%}")
                info_lines.append(f"  Covered: {stats['covered_cells']}/{stats['total_free_cells']}")
                info_lines.append(f"  Uncovered: {stats['uncovered_cells']}")
                info_lines.append(f"  Avg Visits: {stats['average_visits']:.2f}")
                info_lines.append(f"  Revisit Rate: {stats['revisit_ratio']:.1%}")

            # Energy info
            if getattr(task, 'use_energy_constraint', False):
                energy = getattr(task, 'current_energy', 0)
                initial_energy = getattr(task, 'initial_energy', 1000)
                info_lines.append("-" * 25)
                info_lines.append(f"  Energy: {energy:.0f}/{initial_energy:.0f}")

            # Milestones
            milestones = getattr(task, 'achieved_milestones', set())
            if milestones:
                info_lines.append(f"  Milestones: {sorted(milestones)}")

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
        """Draw area coverage specific metrics (coverage over time)."""
        task = self._get_task(env)
        if task is None:
            return

        coverage_map = getattr(task, 'coverage_map', None)
        if coverage_map is None or not coverage_map.coverage_history:
            return

        # Plot coverage rate over time
        coverage_history = coverage_map.coverage_history
        times = history.get('time', np.arange(len(coverage_history)))

        # Truncate to match lengths
        min_len = min(len(times), len(coverage_history))
        times = times[:min_len]
        coverage_history = coverage_history[:min_len]

        ax.plot(times, coverage_history, 'g-', linewidth=2, label='Coverage Rate')

        # Target coverage line
        target_coverage = getattr(task, 'target_coverage', 0.95)
        ax.axhline(y=target_coverage, color='red', linestyle='--', alpha=0.7, label=f'Target ({target_coverage:.0%})')

        # Milestone lines
        milestones = getattr(task, 'coverage_milestones', [0.25, 0.50, 0.75, 0.90])
        for milestone in milestones:
            ax.axhline(y=milestone, color='gray', linestyle=':', alpha=0.3)

        # Fill under curve
        ax.fill_between(times, 0, coverage_history, alpha=0.2, color='green')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Coverage Rate')
        ax.set_ylim([0, 1.05])
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Coverage Progress')

    def get_task_info(self, env: Any) -> Dict[str, Any]:
        """Get area coverage task info."""
        info = super().get_task_info(env)

        task = self._get_task(env)
        if task is not None:
            info['bounds'] = getattr(task, 'bounds', None)
            info['target_coverage'] = getattr(task, 'target_coverage', 0.95)

            coverage_map = getattr(task, 'coverage_map', None)
            if coverage_map is not None:
                stats = coverage_map.get_statistics()
                info.update(stats)

                # Distance to nearest uncovered
                vehicle = self._get_vehicle(env)
                if vehicle is not None:
                    nearest = coverage_map.get_nearest_uncovered(vehicle.position)
                    if nearest is not None:
                        info['distance_to_uncovered'] = float(
                            np.linalg.norm(nearest - vehicle.position[:2])
                        )

        return info

    def get_bounds(self, env: Any) -> Optional[Dict[str, Tuple[float, float]]]:
        """Get bounds from task configuration."""
        task = self._get_task(env)
        if task is None:
            return None

        bounds = getattr(task, 'bounds', None)
        if bounds is None:
            return None

        x_min, x_max, y_min, y_max = bounds
        margin = 20

        return {
            'x': (x_min - margin, x_max + margin),
            'y': (y_min - margin, y_max + margin),
            'z': (-50, 10),
        }

    # =========================================================================
    # Private helper methods
    # =========================================================================

    def _draw_coverage_grid(
        self,
        ax: plt.Axes,
        coverage_map: Any,
        bounds: Tuple[float, float, float, float]
    ) -> None:
        """Draw coverage grid as heatmap."""
        x_min, x_max, y_min, y_max = bounds

        # Get grid data
        if self.show_visit_counts:
            # Show visit counts as heatmap
            grid_data = coverage_map.visit_counts.T
            cmap = 'YlOrRd'
        else:
            # Show coverage state
            grid_data = coverage_map.grid.T
            # Map: -1 (obstacle) -> 0.5, 0 (uncovered) -> 0, 1 (covered) -> 1
            display_grid = np.zeros_like(grid_data, dtype=float)
            display_grid[grid_data == -1] = 0.5  # Obstacles gray
            display_grid[grid_data == 0] = 0.0   # Uncovered red
            display_grid[grid_data == 1] = 1.0   # Covered green
            grid_data = display_grid
            cmap = self.COVERAGE_CMAP

        # Draw heatmap
        im = ax.imshow(
            grid_data,
            extent=[x_min, x_max, y_min, y_max],
            origin='lower',
            cmap=cmap,
            alpha=0.7,
            aspect='equal'
        )

        # Draw obstacle cells in different color
        obstacle_mask = coverage_map.grid.T == -1
        if np.any(obstacle_mask):
            obstacle_grid = np.ma.masked_where(~obstacle_mask, np.ones_like(obstacle_mask))
            ax.imshow(
                obstacle_grid,
                extent=[x_min, x_max, y_min, y_max],
                origin='lower',
                cmap='Greys',
                alpha=0.5,
                aspect='equal'
            )

    def _draw_bounds_2d(
        self,
        ax: plt.Axes,
        bounds: Tuple[float, float, float, float]
    ) -> None:
        """Draw task bounds rectangle in 2D."""
        x_min, x_max, y_min, y_max = bounds

        rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            edgecolor=self.colors['bounds'],
            linewidth=3,
            linestyle='--',
            label='Task Bounds'
        )
        ax.add_patch(rect)

    def _draw_bounds_3d(
        self,
        ax: Axes3D,
        bounds: Tuple[float, float, float, float]
    ) -> None:
        """Draw task bounds as 3D box outline."""
        x_min, x_max, y_min, y_max = bounds
        z_min, z_max = -30, 0  # Depth range

        # Draw vertical edges
        for x in [x_min, x_max]:
            for y in [y_min, y_max]:
                ax.plot([x, x], [y, y], [z_min, z_max],
                       color=self.colors['bounds'], linestyle='--', alpha=0.5)

        # Draw horizontal edges at top and bottom
        for z in [z_min, z_max]:
            ax.plot([x_min, x_max], [y_min, y_min], [z, z],
                   color=self.colors['bounds'], linestyle='--', alpha=0.5)
            ax.plot([x_min, x_max], [y_max, y_max], [z, z],
                   color=self.colors['bounds'], linestyle='--', alpha=0.5)
            ax.plot([x_min, x_min], [y_min, y_max], [z, z],
                   color=self.colors['bounds'], linestyle='--', alpha=0.5)
            ax.plot([x_max, x_max], [y_min, y_max], [z, z],
                   color=self.colors['bounds'], linestyle='--', alpha=0.5)

    def _draw_coverage_surface_3d(
        self,
        ax: Axes3D,
        coverage_map: Any,
        bounds: Tuple[float, float, float, float]
    ) -> None:
        """Draw coverage map as 3D colored surface."""
        x_min, x_max, y_min, y_max = bounds

        # Create meshgrid
        x = np.linspace(x_min, x_max, coverage_map.nx)
        y = np.linspace(y_min, y_max, coverage_map.ny)
        X, Y = np.meshgrid(x, y)

        # Create color array based on coverage
        Z = np.zeros_like(X)  # Flat surface at z=0
        colors = np.zeros((*X.shape, 4))

        grid_t = coverage_map.grid.T  # Transpose for correct orientation

        # Map coverage values to colors
        for i in range(colors.shape[0]):
            for j in range(colors.shape[1]):
                val = grid_t[i, j] if i < grid_t.shape[0] and j < grid_t.shape[1] else 0
                if val == -1:  # Obstacle
                    colors[i, j] = [0.5, 0.5, 0.5, 0.5]
                elif val == 0:  # Uncovered
                    colors[i, j] = [1.0, 0.9, 0.9, 0.5]
                else:  # Covered
                    colors[i, j] = [0.7, 1.0, 0.8, 0.5]

        ax.plot_surface(X, Y, Z, facecolors=colors, shade=False)

    def _draw_sensor_footprint_3d(
        self,
        ax: Axes3D,
        position: np.ndarray,
        radius: float
    ) -> None:
        """Draw sensor footprint circle in 3D."""
        theta = np.linspace(0, 2 * np.pi, 32)
        x = position[0] + radius * np.cos(theta)
        y = position[1] + radius * np.sin(theta)
        z = np.zeros_like(x)  # At water surface

        ax.plot(x, y, z, color=self.colors['vehicle'], linestyle='--', alpha=0.7)

        # Draw cone from vehicle to surface
        ax.plot(
            [position[0], position[0] + radius],
            [position[1], position[1]],
            [position[2], 0],
            color=self.colors['vehicle'], linestyle=':', alpha=0.3
        )
        ax.plot(
            [position[0], position[0] - radius],
            [position[1], position[1]],
            [position[2], 0],
            color=self.colors['vehicle'], linestyle=':', alpha=0.3
        )

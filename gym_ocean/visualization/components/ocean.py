"""
Ocean environment visualization component.

Renders ocean-related elements:
- Water surface
- Ocean currents
- Terrain/seafloor
- Obstacles
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from mpl_toolkits.mplot3d import Axes3D


class OceanRenderer:
    """
    Renders ocean environment elements.

    Handles:
    - Water surface visualization
    - Ocean current vectors
    - Seafloor terrain
    - Obstacles
    """

    DEFAULT_CONFIG = {
        'water_surface_color': '#60a5fa',
        'water_surface_alpha': 0.2,
        'current_color': '#0891b2',
        'terrain_color': '#6b7280',
        'obstacle_color': '#7c3aed',
        'current_scale': 5.0,
        'show_water_surface': True,
        'show_currents': True,
        'current_grid_resolution': 10,
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize ocean renderer.

        Args:
            config: Configuration dictionary
        """
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}

    def draw_water_surface_3d(
        self,
        ax: Axes3D,
        bounds: Dict[str, Tuple[float, float]],
        resolution: int = 20
    ) -> None:
        """
        Draw water surface in 3D.

        Args:
            ax: Matplotlib 3D axis
            bounds: Dictionary with 'x' and 'y' bounds
            resolution: Grid resolution
        """
        if not self.config['show_water_surface']:
            return

        x_min, x_max = bounds.get('x', (-50, 50))
        y_min, y_max = bounds.get('y', (-50, 50))

        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)  # Water surface at z=0

        ax.plot_surface(
            X, Y, Z,
            color=self.config['water_surface_color'],
            alpha=self.config['water_surface_alpha'],
            shade=True
        )

    def draw_current_field_3d(
        self,
        ax: Axes3D,
        ocean: Any,
        bounds: Dict[str, Tuple[float, float]],
        z_level: float = -10.0
    ) -> None:
        """
        Draw ocean current field in 3D.

        Args:
            ax: Matplotlib 3D axis
            ocean: Ocean model with get_current() method
            bounds: Dictionary with 'x' and 'y' bounds
            z_level: Depth level to show currents
        """
        if not self.config['show_currents'] or ocean is None:
            return

        x_min, x_max = bounds.get('x', (-50, 50))
        y_min, y_max = bounds.get('y', (-50, 50))
        res = self.config['current_grid_resolution']

        x_points = np.linspace(x_min, x_max, res)
        y_points = np.linspace(y_min, y_max, res)

        scale = self.config['current_scale']

        for x in x_points:
            for y in y_points:
                try:
                    current = ocean.get_current(np.array([x, y, z_level]))
                    if np.linalg.norm(current[:2]) > 0.01:
                        ax.quiver(
                            x, y, z_level,
                            current[0] * scale, current[1] * scale, current[2] * scale,
                            color=self.config['current_color'],
                            alpha=0.5,
                            arrow_length_ratio=0.3
                        )
                except Exception:
                    pass

    def draw_current_field_2d(
        self,
        ax: plt.Axes,
        ocean: Any,
        bounds: Dict[str, Tuple[float, float]],
        view: str = 'xy',
        z_level: float = -10.0
    ) -> None:
        """
        Draw ocean current field in 2D.

        Args:
            ax: Matplotlib 2D axis
            ocean: Ocean model with get_current() method
            bounds: Dictionary with bounds
            view: 'xy' for top view, 'xz' for side view
            z_level: Depth level (for top view)
        """
        if not self.config['show_currents'] or ocean is None:
            return

        res = self.config['current_grid_resolution']
        scale = self.config['current_scale']

        if view == 'xy':
            x_min, x_max = bounds.get('x', (-50, 50))
            y_min, y_max = bounds.get('y', (-50, 50))

            x_points = np.linspace(x_min, x_max, res)
            y_points = np.linspace(y_min, y_max, res)
            X, Y = np.meshgrid(x_points, y_points)
            U = np.zeros_like(X)
            V = np.zeros_like(Y)

            for i, x in enumerate(x_points):
                for j, y in enumerate(y_points):
                    try:
                        current = ocean.get_current(np.array([x, y, z_level]))
                        U[j, i] = current[0]
                        V[j, i] = current[1]
                    except Exception:
                        pass

            ax.quiver(
                X, Y, U, V,
                color=self.config['current_color'],
                alpha=0.5,
                scale=1 / scale
            )

        elif view == 'xz':
            x_min, x_max = bounds.get('x', (-50, 50))
            z_min, z_max = bounds.get('z', (-50, 0))

            x_points = np.linspace(x_min, x_max, res)
            z_points = np.linspace(z_min, z_max, res // 2)

            for x in x_points:
                for z in z_points:
                    try:
                        current = ocean.get_current(np.array([x, 0, z]))
                        if np.linalg.norm([current[0], current[2]]) > 0.01:
                            ax.arrow(
                                x, z,
                                current[0] * scale, current[2] * scale,
                                head_width=1,
                                head_length=0.5,
                                fc=self.config['current_color'],
                                ec=self.config['current_color'],
                                alpha=0.4
                            )
                    except Exception:
                        pass

    def draw_terrain_3d(
        self,
        ax: Axes3D,
        terrain: Any,
        bounds: Dict[str, Tuple[float, float]],
        resolution: int = 30
    ) -> None:
        """
        Draw terrain/seafloor in 3D.

        Args:
            ax: Matplotlib 3D axis
            terrain: Terrain model with get_depth() method
            bounds: Dictionary with 'x' and 'y' bounds
            resolution: Grid resolution
        """
        if terrain is None:
            return

        x_min, x_max = bounds.get('x', (-50, 50))
        y_min, y_max = bounds.get('y', (-50, 50))

        x = np.linspace(x_min, x_max, resolution)
        y = np.linspace(y_min, y_max, resolution)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        for i in range(resolution):
            for j in range(resolution):
                try:
                    Z[i, j] = -terrain.get_depth(X[i, j], Y[i, j])
                except Exception:
                    Z[i, j] = -50  # Default depth

        ax.plot_surface(
            X, Y, Z,
            cmap='terrain',
            alpha=0.7,
            shade=True
        )

    def draw_terrain_profile(
        self,
        ax: plt.Axes,
        terrain: Any,
        bounds: Dict[str, Tuple[float, float]],
        y_position: float = 0.0,
        resolution: int = 100
    ) -> None:
        """
        Draw terrain profile in side view.

        Args:
            ax: Matplotlib 2D axis
            terrain: Terrain model
            bounds: Dictionary with 'x' bounds
            y_position: Y position for the profile slice
            resolution: Number of sample points
        """
        if terrain is None:
            return

        x_min, x_max = bounds.get('x', (-50, 50))
        x = np.linspace(x_min, x_max, resolution)
        z = np.zeros_like(x)

        for i, xi in enumerate(x):
            try:
                z[i] = -terrain.get_depth(xi, y_position)
            except Exception:
                z[i] = -50

        ax.fill_between(
            x, z, np.full_like(z, z.min() - 10),
            color=self.config['terrain_color'],
            alpha=0.5,
            label='Seafloor'
        )
        ax.plot(x, z, color=self.config['terrain_color'], linewidth=2)

    def draw_obstacles_3d(
        self,
        ax: Axes3D,
        obstacles: List[Dict],
        **kwargs
    ) -> None:
        """
        Draw obstacles in 3D.

        Args:
            ax: Matplotlib 3D axis
            obstacles: List of obstacle dictionaries with 'position' and 'radius'
        """
        for obs in obstacles:
            pos = obs.get('position', [0, 0, 0])
            radius = obs.get('radius', 5.0)

            # Draw sphere
            u = np.linspace(0, 2 * np.pi, 15)
            v = np.linspace(0, np.pi, 10)
            x = pos[0] + radius * np.outer(np.cos(u), np.sin(v))
            y = pos[1] + radius * np.outer(np.sin(u), np.sin(v))
            z = pos[2] + radius * np.outer(np.ones_like(u), np.cos(v))

            ax.plot_surface(
                x, y, z,
                color=self.config['obstacle_color'],
                alpha=0.6
            )

    def draw_obstacles_2d(
        self,
        ax: plt.Axes,
        obstacles: List[Dict],
        view: str = 'xy',
        **kwargs
    ) -> None:
        """
        Draw obstacles in 2D.

        Args:
            ax: Matplotlib 2D axis
            obstacles: List of obstacle dictionaries
            view: 'xy' for top view, 'xz' for side view
        """
        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)

        for obs in obstacles:
            pos = obs.get('position', [0, 0, 0])
            radius = obs.get('radius', 5.0)

            circle = Circle(
                (pos[idx1], pos[idx2]),
                radius,
                fill=True,
                facecolor=self.config['obstacle_color'],
                edgecolor='white',
                linewidth=2,
                alpha=0.6
            )
            ax.add_patch(circle)

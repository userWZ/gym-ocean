#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
3D Ocean Environment Viewer using PyVista.

Provides realistic 3D visualization of underwater environments with:
- Animated water surface with waves
- Underwater blue volume effect
- 3D ocean current vectors
- Seafloor terrain
- AUV path and obstacles

Requirements:
    pip install pyvista

Author: gym-ocean
"""

from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass, field
import numpy as np

try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
except ImportError:
    pv = None  # type: ignore
    PYVISTA_AVAILABLE = False
    print("PyVista not available. Install with: pip install pyvista")


@dataclass
class Ocean3DConfig:
    """Configuration for 3D ocean visualization."""

    # Water surface
    show_water_surface: bool = True
    water_opacity: float = 0.3
    wave_amplitude: float = 1.0
    wave_resolution: int = 100

    # Underwater effect
    show_underwater_volume: bool = True
    underwater_opacity: float = 0.05
    underwater_color: str = '#1e3a5f'

    # Ocean current
    show_current: bool = True
    current_arrow_scale: float = 10.0
    current_density: int = 5

    # Terrain
    terrain_opacity: float = 0.9

    # Path and obstacles
    path_color: str = '#22c55e'
    path_line_width: float = 4.0
    obstacle_color: str = '#a855f7'
    obstacle_opacity: float = 0.6

    # Vehicle
    vehicle_color: str = '#f59e0b'
    vehicle_size: float = 3.0

    # General
    background_color: str = '#e0f2fe'  # Light sky blue
    window_size: Tuple[int, int] = (1400, 900)


class Ocean3DViewer:
    """
    3D Ocean Environment Viewer using PyVista.

    Provides realistic underwater visualization with proper depth rendering,
    transparency, and volumetric effects.

    Usage:
        from gym_ocean.utils.visualization import Ocean3DViewer

        viewer = Ocean3DViewer()
        viewer.plot_environment(env, save_path='ocean_3d.png')

        # Or interactive
        viewer.show_interactive(env)
    """

    def __init__(self, config: Optional[Ocean3DConfig] = None):
        """Initialize the 3D viewer."""
        if not PYVISTA_AVAILABLE:
            raise ImportError("PyVista is required. Install with: pip install pyvista")

        self.config = config or Ocean3DConfig()
        self.plotter = None

    def plot_environment(
        self,
        env,
        save_path: Optional[str] = None,
        show: bool = True,
        interactive: bool = False
    ) -> Optional[pv.Plotter]:
        """
        Plot 3D ocean environment.

        Args:
            env: AUVEnv instance (after reset)
            save_path: Optional path to save screenshot
            show: Whether to display the plot
            interactive: If True, enables interactive mode

        Returns:
            PyVista Plotter object
        """
        # Create plotter
        if interactive:
            self.plotter = pv.Plotter(window_size=self.config.window_size)
        else:
            self.plotter = pv.Plotter(
                window_size=self.config.window_size,
                off_screen=not show
            )

        # Get environment bounds
        bounds = self._get_bounds(env)

        # Add elements in order (back to front for proper rendering)
        # 1. Underwater volume (background)
        if self.config.show_underwater_volume:
            self._add_underwater_volume(bounds)

        # 2. Seafloor terrain
        if hasattr(env, 'terrain') and env.terrain is not None:
            self._add_terrain(env.terrain)
        else:
            self._add_flat_seafloor(bounds)

        # 3. Ocean current vectors
        if self.config.show_current and hasattr(env, 'current') and env.current is not None:
            self._add_current_field(env.current, bounds)

        # 4. Obstacles
        if hasattr(env, 'obstacles') and env.obstacles:
            self._add_obstacles(env.obstacles)

        # 5. Reference path
        if hasattr(env, 'path') and env.path is not None:
            self._add_path(env.path)

        # 6. Vehicle
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            self._add_vehicle(env.vehicle)

        # 7. Water surface (on top)
        if self.config.show_water_surface:
            self._add_water_surface(bounds)

        # Configure camera and lighting
        self._setup_scene(bounds)

        # Show or save
        if save_path:
            self.plotter.screenshot(save_path)
            print(f"Saved 3D view to: {save_path}")

        if show:
            if interactive:
                self.plotter.show()
            else:
                self.plotter.show(auto_close=True)

        return self.plotter

    def _get_bounds(self, env) -> Dict[str, Tuple[float, float]]:
        """Get environment spatial bounds."""
        bounds = {
            'x': (-50, 250),
            'y': (-100, 100),
            'z': (-100, 5)  # Negative is underwater, positive is above
        }

        if hasattr(env, 'path') and env.path is not None:
            if hasattr(env.path, 'waypoints'):
                wps = np.asarray(env.path.waypoints)
                margin = 30
                bounds['x'] = (wps[:, 0].min() - margin, wps[:, 0].max() + margin)
                bounds['y'] = (wps[:, 1].min() - margin, wps[:, 1].max() + margin)
                z_min = min(-80, wps[:, 2].min() - 20)
                bounds['z'] = (z_min, 5)

        if hasattr(env, 'terrain') and env.terrain is not None:
            bounds['x'] = (env.terrain.x_min, env.terrain.x_max)
            bounds['y'] = (env.terrain.y_min, env.terrain.y_max)
            # Terrain depth is positive, convert to negative z
            bounds['z'] = (-env.terrain.terrain_data.max() - 10, 5)

        return bounds

    def _add_water_surface(self, bounds: Dict):
        """Add animated water surface with waves."""
        res = self.config.wave_resolution
        amp = self.config.wave_amplitude

        x = np.linspace(bounds['x'][0], bounds['x'][1], res)
        y = np.linspace(bounds['y'][0], bounds['y'][1], res)
        X, Y = np.meshgrid(x, y)

        # Generate waves using multiple frequencies
        freq1, freq2, freq3 = 0.02, 0.03, 0.015
        Z = (amp * np.sin(freq1 * X + freq2 * Y) +
             amp * 0.6 * np.sin(freq2 * X * 1.3 - freq1 * Y * 0.8) +
             amp * 0.4 * np.cos(freq3 * X + freq3 * Y * 1.5))

        # Create structured grid
        grid = pv.StructuredGrid(X, Y, Z)

        # Add water surface with gradient coloring
        grid['elevation'] = Z.flatten()

        self.plotter.add_mesh(
            grid,
            scalars='elevation',
            cmap='Blues',
            opacity=self.config.water_opacity,
            show_edges=False,
            smooth_shading=True,
            specular=0.8,  # Reflective water surface
            specular_power=50,
            show_scalar_bar=False,  # Hide colorbar for water
        )

        # Add subtle wave lines
        for i in range(0, res, res // 10):
            line_points = np.column_stack([X[i, :], Y[i, :], Z[i, :] + 0.1])
            line = pv.lines_from_points(line_points)
            self.plotter.add_mesh(line, color='white', opacity=0.2, line_width=1)

    def _add_underwater_volume(self, bounds: Dict):
        """Add underwater blue volume effect."""
        x_min, x_max = bounds['x']
        y_min, y_max = bounds['y']
        z_min, z_max = bounds['z']

        # Create a box for underwater volume
        box = pv.Box(bounds=[x_min, x_max, y_min, y_max, z_min, 0])

        self.plotter.add_mesh(
            box,
            color=self.config.underwater_color,
            opacity=self.config.underwater_opacity,
            style='surface',
        )

        # Add depth gradient layers
        n_layers = 5
        for i, z_level in enumerate(np.linspace(z_min * 0.2, z_min * 0.9, n_layers)):
            plane = pv.Plane(
                center=((x_min + x_max) / 2, (y_min + y_max) / 2, z_level),
                direction=(0, 0, 1),
                i_size=x_max - x_min,
                j_size=y_max - y_min,
            )
            opacity = 0.02 + 0.02 * i
            self.plotter.add_mesh(
                plane,
                color='#0c4a6e',
                opacity=opacity,
            )

    def _add_terrain(self, terrain):
        """Add seafloor terrain."""
        nx, ny = terrain.terrain_data.shape
        x = np.linspace(terrain.x_min, terrain.x_max, nx)
        y = np.linspace(terrain.y_min, terrain.y_max, ny)
        X, Y = np.meshgrid(x, y)

        # Convert positive depth to negative z
        Z = -terrain.terrain_data.T

        grid = pv.StructuredGrid(X, Y, Z)
        grid['depth'] = (-Z).flatten()  # For coloring

        # Seafloor colormap (sandy to dark rock)
        self.plotter.add_mesh(
            grid,
            scalars='depth',
            cmap='copper_r',  # Brown/sandy colormap
            opacity=self.config.terrain_opacity,
            show_edges=False,
            smooth_shading=True,
            show_scalar_bar=False,  # Hide colorbar for terrain
        )

    def _add_flat_seafloor(self, bounds: Dict):
        """Add flat seafloor when no terrain data."""
        x_min, x_max = bounds['x']
        y_min, y_max = bounds['y']
        z_floor = bounds['z'][0]

        plane = pv.Plane(
            center=((x_min + x_max) / 2, (y_min + y_max) / 2, z_floor),
            direction=(0, 0, 1),
            i_size=x_max - x_min,
            j_size=y_max - y_min,
            i_resolution=20,
            j_resolution=20,
        )

        self.plotter.add_mesh(
            plane,
            color='#8B7355',  # Sandy brown
            opacity=self.config.terrain_opacity,
            smooth_shading=True,
        )

    def _add_current_field(self, current, bounds: Dict):
        """Add 3D ocean current vectors."""
        density = self.config.current_density
        scale = self.config.current_arrow_scale

        x = np.linspace(bounds['x'][0], bounds['x'][1], density)
        y = np.linspace(bounds['y'][0], bounds['y'][1], density)
        z_levels = np.linspace(bounds['z'][0] * 0.3, bounds['z'][0] * 0.8, 3)

        points = []
        vectors = []

        for z in z_levels:
            for xi in x:
                for yi in y:
                    try:
                        if hasattr(current, 'get_velocity'):
                            vel = current.get_velocity(np.array([xi, yi, z]))
                        elif callable(current):
                            state = np.array([xi, yi, z, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                            vel = current(state)[:3]
                        else:
                            continue

                        if np.linalg.norm(vel) > 0.01:
                            points.append([xi, yi, z])
                            vectors.append(vel * scale)
                    except:
                        continue

        if not points:
            return

        points = np.array(points)
        vectors = np.array(vectors)

        # Create arrow glyphs
        pdata = pv.PolyData(points)
        pdata['vectors'] = vectors
        pdata['magnitude'] = np.linalg.norm(vectors, axis=1)

        arrows = pdata.glyph(
            orient='vectors',
            scale='magnitude',
            factor=0.1,
            geom=pv.Arrow(),
        )

        self.plotter.add_mesh(
            arrows,
            scalars='magnitude',
            cmap='YlGnBu',
            opacity=0.7,
            show_scalar_bar=False,  # Hide colorbar for current
        )

    def _add_obstacles(self, obstacles):
        """Add spherical obstacles."""
        for obs in obstacles:
            pos = obs.position
            r = obs.radius

            sphere = pv.Sphere(radius=r, center=(pos[0], pos[1], pos[2]))

            self.plotter.add_mesh(
                sphere,
                color=self.config.obstacle_color,
                opacity=self.config.obstacle_opacity,
                smooth_shading=True,
            )

    def _add_path(self, path):
        """Add reference path."""
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                n_samples = 200
                u_vals = np.linspace(0, path.length, n_samples)
                points = np.array([path(u) for u in u_vals])

                # Create spline through points
                spline = pv.Spline(points, n_points=500)

                self.plotter.add_mesh(
                    spline,
                    color=self.config.path_color,
                    line_width=self.config.path_line_width,
                    render_lines_as_tubes=True,
                    label='Reference Path',
                )
            except:
                pass

        # Add waypoint markers
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            wp_points = pv.PolyData(wps)

            self.plotter.add_mesh(
                wp_points,
                color=self.config.path_color,
                point_size=15,
                render_points_as_spheres=True,
            )

    def _add_vehicle(self, vehicle):
        """Add AUV vehicle marker."""
        pos = vehicle.position
        attitude = vehicle.attitude

        # Create AUV body (elongated ellipsoid)
        auv = pv.ParametricEllipsoid(
            xradius=self.config.vehicle_size * 2,
            yradius=self.config.vehicle_size * 0.5,
            zradius=self.config.vehicle_size * 0.5,
        )

        # Rotate based on attitude
        auv.rotate_x(np.rad2deg(attitude[0]))  # Roll
        auv.rotate_y(np.rad2deg(attitude[1]))  # Pitch
        auv.rotate_z(np.rad2deg(attitude[2]))  # Yaw

        # Translate to position
        auv.translate(pos, inplace=True)

        self.plotter.add_mesh(
            auv,
            color=self.config.vehicle_color,
            opacity=1.0,
            smooth_shading=True,
            specular=0.5,
            label='AUV',
        )

        # Add heading indicator (small arrow)
        heading = attitude[2]
        arrow_length = self.config.vehicle_size * 3
        arrow_end = pos + arrow_length * np.array([
            np.cos(heading), np.sin(heading), 0
        ])

        arrow = pv.Arrow(
            start=pos,
            direction=arrow_end - pos,
            scale=arrow_length,
        )
        self.plotter.add_mesh(arrow, color='red', opacity=0.8)

    def _setup_scene(self, bounds: Dict):
        """Configure camera, lighting, and scene settings."""
        # Background color (sky)
        self.plotter.set_background(self.config.background_color)

        # Camera position (isometric view from above)
        x_center = (bounds['x'][0] + bounds['x'][1]) / 2
        y_center = (bounds['y'][0] + bounds['y'][1]) / 2
        z_center = (bounds['z'][0] + bounds['z'][1]) / 2

        x_range = bounds['x'][1] - bounds['x'][0]
        y_range = bounds['y'][1] - bounds['y'][0]
        distance = max(x_range, y_range) * 1.5

        self.plotter.camera_position = [
            (x_center + distance * 0.8, y_center - distance * 0.8, distance * 0.5),
            (x_center, y_center, z_center),
            (0, 0, 1),
        ]

        # Add axes
        self.plotter.add_axes(
            xlabel='North [m]',
            ylabel='East [m]',
            zlabel='Depth [m]',
        )

    def close(self):
        """Close the plotter."""
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None


# =============================================================================
# Convenience Functions
# =============================================================================

def plot_ocean_3d(
    env,
    save_path: Optional[str] = None,
    show: bool = True,
    **kwargs
) -> Optional[pv.Plotter]:
    """
    Quick function to create 3D ocean visualization.

    Args:
        env: AUVEnv instance
        save_path: Optional path to save screenshot
        show: Whether to display
        **kwargs: Additional config options

    Returns:
        PyVista Plotter

    Example:
        from gym_ocean.utils.visualization import plot_ocean_3d
        env = AUVEnv()
        env.reset()
        plot_ocean_3d(env, save_path='ocean.png')
    """
    if not PYVISTA_AVAILABLE:
        raise ImportError("PyVista required. Install with: pip install pyvista")

    config = Ocean3DConfig(**kwargs)
    viewer = Ocean3DViewer(config)
    return viewer.plot_environment(env, save_path=save_path, show=show)


def show_ocean_interactive(env, **kwargs):
    """
    Show interactive 3D ocean viewer.

    Args:
        env: AUVEnv instance
        **kwargs: Additional config options
    """
    if not PYVISTA_AVAILABLE:
        raise ImportError("PyVista required. Install with: pip install pyvista")

    config = Ocean3DConfig(**kwargs)
    viewer = Ocean3DViewer(config)
    viewer.plot_environment(env, show=True, interactive=True)

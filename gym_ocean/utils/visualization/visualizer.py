#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified AUV Visualization Module

A single, clean visualization system for gym-ocean environments.

Features:
    1. plot_initial_state() - Visualize environment after reset (for scene configuration)
    2. render() - Real-time Gymnasium rendering with sonar and subplots
    3. plot_rollout_results() - Post-episode analysis with saved figures

Author: gym-ocean
Version: 3.0
"""

from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field
from collections import deque
import time
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Circle, Wedge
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
        'path': '#16a34a',          # Green - reference path
        'trajectory': '#dc2626',     # Red - AUV trajectory
        'obstacle': '#7c3aed',       # Purple - obstacles
        'terrain': '#6b7280',        # Gray - seafloor
        'current': '#0891b2',        # Cyan - ocean current
        'sonar_hit': '#ef4444',      # Red - sonar hit
        'sonar_clear': '#22c55e',    # Green - sonar clear
        'vehicle': '#f59e0b',        # Orange - vehicle marker
        'start': '#22c55e',          # Green - start position
        'goal': '#ef4444',           # Red - goal position
        'water_surface': '#60a5fa',  # Light blue - water surface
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

    # 3D environment settings (simple mode)
    # For realistic 3D with waves/current/underwater effects, use Ocean3DViewer (PyVista)
    show_water_surface: bool = True  # Show simple water surface plane


# =============================================================================
# Data History Container
# =============================================================================

class DataHistory:
    """Container for storing episode data history."""

    def __init__(self, maxlen: int = 1000):
        self.maxlen = maxlen
        self.reset()

    def reset(self):
        """Clear all history."""
        self.time = deque(maxlen=self.maxlen)
        self.position = deque(maxlen=self.maxlen)
        self.velocity = deque(maxlen=self.maxlen)
        self.attitude = deque(maxlen=self.maxlen)
        self.action = deque(maxlen=self.maxlen)
        self.actuators = deque(maxlen=self.maxlen)  # [n/thrust, delta_r, delta_s]
        self.errors = deque(maxlen=self.maxlen)      # [cross_track, heading, pitch]
        self.reward = deque(maxlen=self.maxlen)
        self.cumulative_reward = deque(maxlen=self.maxlen)
        self.sensor_readings = deque(maxlen=self.maxlen)
        # Store reference path for trajectory comparison
        self.reference_path = None
        self.path_waypoints = None

    def update(self, env, action: np.ndarray):
        """Update history with current environment state."""
        # Time
        step_size = env.config.get('step_size', 0.1) if hasattr(env, 'config') else 0.1
        current_time = len(self.time) * step_size
        self.time.append(current_time)

        # Store reference path on first update
        if self.reference_path is None and hasattr(env, 'path') and env.path is not None:
            self.reference_path = env.path
            if hasattr(env.path, 'waypoints'):
                self.path_waypoints = np.asarray(env.path.waypoints).copy()

        # Vehicle state
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            self.position.append(env.vehicle.position.copy())
            self.velocity.append(env.vehicle.velocity.copy())
            self.attitude.append(env.vehicle.attitude.copy())

            # Actuators (unified interface)
            if hasattr(env.vehicle, 'actuators'):
                act = env.vehicle.actuators
                if hasattr(act, 'n'):  # Remus100
                    self.actuators.append([act.n, act.delta_r, act.delta_s])
                elif hasattr(act, 'thrust'):  # NTNU
                    self.actuators.append([act.thrust, act.rudder_angle, act.elevator_angle])
                else:
                    self.actuators.append([0, 0, 0])
            else:
                self.actuators.append([0, 0, 0])
        else:
            self.position.append(np.zeros(3))
            self.velocity.append(np.zeros(3))
            self.attitude.append(np.zeros(3))
            self.actuators.append([0, 0, 0])

        # Action
        self.action.append(action.copy() if action is not None else np.zeros(3))

        # Tracking errors
        if hasattr(env, 'path_follower') and env.path_follower is not None:
            cross_track = getattr(env.path_follower, 'cross_track_error', 0.0)
            heading = getattr(env.path_follower, 'heading_error', 0.0)
            pitch = getattr(env.path_follower, 'pitch_error', 0.0)
            self.errors.append([cross_track, heading, pitch])
        else:
            self.errors.append([0, 0, 0])

        # Reward
        if hasattr(env, '_episode_return'):
            self.cumulative_reward.append(env._episode_return)
        else:
            self.cumulative_reward.append(0)

        # Sensor readings (for sonar visualization)
        if hasattr(env, 'sensor_system') and env.sensor_system is not None:
            readings = env.sensor_system.get_sensor_readings()
            self.sensor_readings.append(readings.copy() if readings is not None else None)
        else:
            self.sensor_readings.append(None)

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """Convert all histories to numpy arrays."""
        return {
            'time': np.array(self.time),
            'position': np.array(self.position),
            'velocity': np.array(self.velocity),
            'attitude': np.array(self.attitude),
            'action': np.array(self.action),
            'actuators': np.array(self.actuators),
            'errors': np.array(self.errors),
            'cumulative_reward': np.array(self.cumulative_reward),
        }

    def __len__(self):
        return len(self.time)


# =============================================================================
# Main Visualizer Class
# =============================================================================

class AUVVisualizer:
    """
    Unified AUV visualization system.

    Provides three main visualization modes:
    1. plot_initial_state() - Static visualization of environment setup
    2. render() - Real-time Gymnasium render with sonar and metrics
    3. plot_rollout_results() - Post-episode analysis figures

    Usage:
        # As Gymnasium renderer
        env = AUVEnv(render_mode='human')  # Uses this internally

        # For post-episode analysis
        viz = AUVVisualizer()
        viz.plot_initial_state(env)

        for step in range(max_steps):
            action = policy(obs)
            obs, reward, done, truncated, info = env.step(action)
            viz.update(env, action)

        viz.plot_rollout_results(save_dir='./results')
    """

    def __init__(
        self,
        render_mode: str = 'human',
        render_fps: int = 10,
        config: Optional[VisualizationConfig] = None
    ):
        """
        Initialize the visualizer.

        Args:
            render_mode: 'human' for display, 'rgb_array' for video recording
            render_fps: Target frames per second for rendering
            config: Visualization configuration
        """
        self.render_mode = render_mode
        self.render_fps = render_fps
        self.config = config or VisualizationConfig()

        # Data history
        self.history = DataHistory(maxlen=self.config.history_length)

        # Figure state (for render)
        self.fig = None
        self.axes = {}
        self.lines = {}
        self._static_drawn = False

        # Frame control
        self.last_render_time = 0
        self._last_frame = None

        # Enable interactive mode for human rendering
        if render_mode == 'human':
            plt.ion()

    # =========================================================================
    # 1. Initial State Visualization
    # =========================================================================

    def plot_initial_state(
        self,
        env,
        show_current: bool = True,
        show_sonar_range: bool = True,
        save_path: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> plt.Figure:
        """
        Visualize environment after reset - for scene configuration and debugging.

        Shows:
        - Reference path with waypoints
        - Obstacles
        - Terrain (if available)
        - Ocean current field (2D top view only)
        - Initial vehicle position with sonar range
        - Simple water surface

        For realistic 3D visualization with waves, underwater effects and
        3D current vectors, use Ocean3DViewer (PyVista).

        Args:
            env: AUVEnv instance (after reset)
            show_current: Whether to show ocean current field in 2D top view
            show_sonar_range: Whether to show sonar detection range
            save_path: Optional path to save figure
            figsize: Optional figure size

        Returns:
            matplotlib Figure
        """
        figsize = figsize or self.config.static_figsize
        fig = plt.figure(figsize=figsize)

        # Create 2x2 layout: 3D main + 3 subplots
        ax_3d = fig.add_subplot(2, 2, 1, projection='3d')
        ax_top = fig.add_subplot(2, 2, 2)   # Top-down view (XY)
        ax_side = fig.add_subplot(2, 2, 3)  # Side view (XZ)
        ax_info = fig.add_subplot(2, 2, 4)  # Info panel

        # Draw 3D environment (simple view)
        self._draw_3d_environment(ax_3d, env, show_sonar_range)

        # Draw 2D views
        self._draw_top_view(ax_top, env, show_current)
        self._draw_side_view(ax_side, env)

        # Draw info panel
        self._draw_info_panel(ax_info, env)

        fig.suptitle('Environment Initial State', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved initial state figure to: {save_path}")

        plt.show()
        return fig

    def _draw_3d_environment(self, ax, env, show_sonar_range: bool = True):
        """
        Draw simplified 3D environment view for matplotlib composite plots.

        Coordinate system: z=0 at surface, negative z for underwater depth.

        Args:
            ax: 3D matplotlib axis
            env: Environment instance
            show_sonar_range: Whether to show sonar detection range
        """
        colors = self.config.colors

        # Get environment bounds (z is negative for depth)
        bounds = self._get_path_bounds_negative(env)

        # 1. Draw ocean volume cube (z=0 at top, negative z for depth)
        self._draw_ocean_cube_negative(ax, bounds)

        # 2. Draw obstacles
        if hasattr(env, 'obstacles') and env.obstacles:
            self._draw_obstacles_3d(ax, env.obstacles, colors['obstacle'])

        # 3. Draw path (uses negative z directly)
        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_3d_negative(ax, env.path, colors['path'])

        # 4. Draw vehicle position (uses negative z directly)
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            ax.scatter(pos[0], pos[1], pos[2], c=colors['vehicle'], s=150, marker='o',
                      edgecolors='white', linewidths=2, label='AUV', zorder=10)

            # Sonar range
            if show_sonar_range and hasattr(env, 'sensor_system') and env.sensor_system is not None:
                sonar_range = env.sensor_system.sonar_range
                self._draw_sonar_range_3d(ax, pos, sonar_range)

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')
        ax.set_title('3D Environment')

        # Set explicit axis limits (only 3m above water)
        ax.set_xlim(bounds['x'])
        ax.set_ylim(bounds['y'])
        ax.set_zlim(bounds['z'])

        ax.legend(loc='upper right', fontsize=8)

    def _get_path_bounds_negative(self, env) -> Dict[str, Tuple[float, float]]:
        """Get bounds with negative z for depth (dynamically calculated)."""
        bounds = {
            'x': (-10, 50),
            'y': (-30, 30),
            'z': (-50, 10)  # Default: z=0 is surface, only show 10m above water
        }

        if hasattr(env, 'path') and env.path is not None:
            if hasattr(env.path, 'waypoints'):
                wps = np.asarray(env.path.waypoints)
                margin = 20
                bounds['x'] = (wps[:, 0].min() - margin, wps[:, 0].max() + margin)
                bounds['y'] = (wps[:, 1].min() - margin, wps[:, 1].max() + margin)
                # Calculate seafloor depth dynamically from path (add 10m margin below deepest point)
                z_min = wps[:, 2].min() - 10
                bounds['z'] = (z_min, 10)

        return bounds

    def _draw_ocean_cube_negative(self, ax, bounds: Dict):
        """
        Draw ocean volume cube with negative z for depth.

        z=0 is water surface, negative z is underwater.
        """
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        x_min, x_max = bounds['x']
        y_min, y_max = bounds['y']
        z_surface = 0  # Water surface
        z_seafloor = bounds['z'][0]  # Seafloor (most negative)

        water_color = self.config.colors['water_surface']
        fill_color = '#60a5fa'
        edge_color = '#3b82f6'

        # 1. Water surface at z=0
        x = np.linspace(x_min, x_max, 10)
        y = np.linspace(y_min, y_max, 10)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        ax.plot_surface(X, Y, Z, color=water_color, alpha=0.5,
                       linewidth=0, shade=True, zorder=100)

        # 2. Cube faces (underwater volume)
        faces = [
            # Seafloor (bottom, at z_seafloor)
            [(x_min, y_min, z_seafloor), (x_max, y_min, z_seafloor),
             (x_max, y_max, z_seafloor), (x_min, y_max, z_seafloor)],
            # Front (y_min)
            [(x_min, y_min, z_surface), (x_max, y_min, z_surface),
             (x_max, y_min, z_seafloor), (x_min, y_min, z_seafloor)],
            # Back (y_max)
            [(x_min, y_max, z_surface), (x_max, y_max, z_surface),
             (x_max, y_max, z_seafloor), (x_min, y_max, z_seafloor)],
            # Left (x_min)
            [(x_min, y_min, z_surface), (x_min, y_max, z_surface),
             (x_min, y_max, z_seafloor), (x_min, y_min, z_seafloor)],
            # Right (x_max)
            [(x_max, y_min, z_surface), (x_max, y_max, z_surface),
             (x_max, y_max, z_seafloor), (x_max, y_min, z_seafloor)],
        ]

        for face in faces:
            poly = Poly3DCollection([face], alpha=0.15, facecolor=fill_color,
                                   edgecolor=edge_color, linewidth=1)
            ax.add_collection3d(poly)

        # 3. Vertical edges
        for xi, yi in [(x_min, y_min), (x_max, y_min), (x_min, y_max), (x_max, y_max)]:
            ax.plot([xi, xi], [yi, yi], [z_surface, z_seafloor],
                    color=edge_color, alpha=0.7, lw=1.5)

    def _draw_path_3d_negative(self, ax, path, color: str, n_samples: int = 200):
        """Draw path using negative z values directly."""
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u_vals = np.linspace(0, path.length, n_samples)
                points = np.array([path(u) for u in u_vals])
                ax.plot3D(points[:, 0], points[:, 1], points[:, 2],
                         color=color, linestyle='--', linewidth=2, alpha=0.7,
                         label='Reference Path')
            except:
                pass

        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2],
                        color=color, s=50, marker='^', alpha=0.8,
                        edgecolors='white', linewidths=1)

    def _draw_water_surface_simple(self, ax, bounds: Dict):
        """
        Draw simple flat water surface at z=0.

        For realistic wave effects, use Ocean3DViewer (PyVista).
        """
        x_min, x_max = bounds['x']
        y_min, y_max = bounds['y']

        # Create simple grid at water surface (z=0)
        x = np.linspace(x_min, x_max, 10)
        y = np.linspace(y_min, y_max, 10)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)

        # Plot simple blue surface
        ax.plot_surface(
            X, Y, Z,
            color=self.config.colors['water_surface'],
            alpha=0.3,
            linewidth=0.5,
            edgecolor='white',
            shade=True,
            zorder=100
        )

    def _draw_top_view(self, ax, env, show_current: bool = True):
        """Draw top-down (XY) view with optional current field."""
        colors = self.config.colors

        # Current field
        if show_current and hasattr(env, 'current') and env.current is not None:
            self._draw_current_field_2d(ax, env.current)

        # Path
        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_2d(ax, env.path, colors['path'], view='xy')

        # Obstacles
        if hasattr(env, 'obstacles') and env.obstacles:
            for obs in env.obstacles:
                circle = Circle((obs.position[0], obs.position[1]), obs.radius,
                               color=colors['obstacle'], alpha=0.5)
                ax.add_patch(circle)

        # Vehicle
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            yaw = env.vehicle.attitude[2]
            ax.scatter(pos[0], pos[1], c=colors['vehicle'], s=100, marker='o',
                      edgecolors='white', linewidths=2, zorder=10)
            # Heading arrow
            arrow_len = 5
            ax.arrow(pos[0], pos[1], arrow_len*np.cos(yaw), arrow_len*np.sin(yaw),
                    head_width=2, head_length=1, fc=colors['vehicle'], ec=colors['vehicle'])

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_title('Top View (XY Plane)')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    def _draw_side_view(self, ax, env):
        """
        Draw side (XZ) view with negative z for depth.

        From top to bottom: water surface (z=0), path, seafloor (most negative z).
        """
        colors = self.config.colors

        # Get bounds
        bounds = self._get_path_bounds_negative(env)
        x_min, x_max = bounds['x']
        z_seafloor = bounds['z'][0]  # Most negative (deepest)

        # 1. Draw water surface at z=0 (top)
        ax.axhline(y=0, color=colors['water_surface'], linewidth=3, alpha=0.9, label='Water Surface')
        ax.fill_between([x_min, x_max], 0, 2, color=colors['water_surface'], alpha=0.3)

        # 2. Draw path (negative z values)
        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_side_negative(ax, env.path, colors['path'])

        # 3. Draw obstacles (negative z)
        if hasattr(env, 'obstacles') and env.obstacles:
            for obs in env.obstacles:
                circle = Circle((obs.position[0], obs.position[2]), obs.radius,
                               color=colors['obstacle'], alpha=0.5)
                ax.add_patch(circle)

        # 4. Draw vehicle (negative z)
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            ax.scatter(pos[0], pos[2], c=colors['vehicle'], s=100, marker='o',
                      edgecolors='white', linewidths=2, zorder=10, label='AUV')

        # 5. Draw seafloor at bottom (most negative z)
        ax.axhline(y=z_seafloor, color='#8B7355', linewidth=2, alpha=0.8, label='Seafloor')
        ax.fill_between([x_min, x_max], z_seafloor, z_seafloor - 5,
                       color='#8B7355', alpha=0.5)

        # Set limits: z=0 at top, negative going down
        ax.set_xlim([x_min, x_max])
        ax.set_ylim([z_seafloor - 5, 5])

        ax.set_xlabel('North [m]')
        ax.set_ylabel('Depth [m]')
        ax.set_title('Side View (XZ Plane)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)

    def _draw_path_side_negative(self, ax, path, color: str, n_samples: int = 200):
        """Draw path in side view using negative z directly."""
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u_vals = np.linspace(0, path.length, n_samples)
                points = np.array([path(u) for u in u_vals])
                ax.plot(points[:, 0], points[:, 2],
                       color=color, linestyle='--', linewidth=2, alpha=0.7,
                       label='Reference Path')
            except:
                pass

        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            ax.scatter(wps[:, 0], wps[:, 2],
                      color=color, s=50, marker='^', alpha=0.8)

    def _draw_info_panel(self, ax, env):
        """Draw environment information panel."""
        ax.axis('off')

        info_lines = ["Environment Configuration", "=" * 30]

        # Task
        if hasattr(env, 'task_name'):
            info_lines.append(f"Task: {env.task_name}")

        # Vehicle
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            info_lines.append(f"Initial Position: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}]")

        # Path
        if hasattr(env, 'path') and env.path is not None:
            if hasattr(env.path, 'length'):
                info_lines.append(f"Path Length: {env.path.length:.1f} m")
            if hasattr(env.path, 'waypoints'):
                info_lines.append(f"Waypoints: {len(env.path.waypoints)}")

        # Obstacles
        if hasattr(env, 'obstacles'):
            info_lines.append(f"Obstacles: {len(env.obstacles)}")

        # Ocean current
        if hasattr(env, 'current') and env.current is not None:
            info_lines.append(f"Ocean Current: Enabled")
        else:
            info_lines.append(f"Ocean Current: None")

        # Terrain
        if hasattr(env, 'terrain') and env.terrain is not None:
            info_lines.append(f"Terrain: Enabled")
        else:
            info_lines.append(f"Terrain: Flat")

        # Sensor
        if hasattr(env, 'sensor_system') and env.sensor_system is not None:
            ss = env.sensor_system
            info_lines.append(f"Sonar Range: {ss.sonar_range:.1f} m")
            info_lines.append(f"Sensor Grid: {ss.sensor_suite}")

        info_text = "\n".join(info_lines)
        ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_title('Environment Info')

    # =========================================================================
    # 2. Gymnasium Render (Real-time)
    # =========================================================================

    def render(self, env, force_update: bool = False) -> Optional[np.ndarray]:
        """
        Gymnasium-compatible render method.

        Layout (2x3 grid):
        - [0,0] 3D trajectory with sonar beams
        - [0,1] Tracking errors (cross-track, heading)
        - [0,2] Velocity components (u, v, w)
        - [1,0] Actions (RL output)
        - [1,1] Actuators (thrust, rudder, elevator)
        - [1,2] Performance metrics panel

        Args:
            env: AUVEnv instance
            force_update: If True, skip frame rate control (for video recording)

        Returns:
            RGB array if render_mode='rgb_array', None otherwise
        """
        # Frame rate control (skip if force_update for video recording)
        if not force_update:
            current_time = time.time()
            if current_time - self.last_render_time < 1.0 / self.render_fps:
                return self._last_frame if self.render_mode == 'rgb_array' else None
            self.last_render_time = current_time

        # Setup figure on first call
        if self.fig is None:
            self._setup_render_figure()

        # Update all plots
        self._update_render_plots(env)

        # Refresh display
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        if self.render_mode == 'rgb_array':
            frame = self._fig_to_array()
            self._last_frame = frame
            return frame
        elif self.render_mode == 'human':
            plt.pause(0.001)

        return None

    def _setup_render_figure(self):
        """Setup the render figure with 2x3 layout."""
        # Choose backend based on render mode
        if self.render_mode == 'rgb_array':
            matplotlib.use('Agg')  # Non-interactive for video recording
        else:
            try:
                matplotlib.use('TkAgg')  # Interactive for display
            except:
                matplotlib.use('Agg')  # Fallback

        self.fig = plt.figure(figsize=self.config.render_figsize)
        self.fig.suptitle('AUV Real-time Monitor', fontsize=14, fontweight='bold')

        # Create axes (2 rows, 3 columns)
        self.axes['3d'] = self.fig.add_subplot(2, 3, 1, projection='3d')
        self.axes['error'] = self.fig.add_subplot(2, 3, 2)
        self.axes['velocity'] = self.fig.add_subplot(2, 3, 3)
        self.axes['action'] = self.fig.add_subplot(2, 3, 4)
        self.axes['actuator'] = self.fig.add_subplot(2, 3, 5)
        self.axes['metrics'] = self.fig.add_subplot(2, 3, 6)

        # Initialize line objects for efficient updating
        self._init_render_lines()

        plt.tight_layout()

        if self.render_mode == 'human':
            plt.show(block=False)
            plt.pause(0.001)

    def _init_render_lines(self):
        """Initialize empty line objects for real-time updating."""
        colors = self.config.colors

        # 3D trajectory
        self.lines['trajectory'], = self.axes['3d'].plot3D(
            [], [], [], color=colors['trajectory'], linewidth=2, label='Trajectory'
        )

        # Error lines
        self.lines['cross_track'], = self.axes['error'].plot(
            [], [], 'r-', linewidth=1.5, label='Cross-track [m]'
        )
        self.lines['heading'], = self.axes['error'].plot(
            [], [], 'b-', linewidth=1.5, label='Heading [rad]'
        )
        self.axes['error'].set_title('Tracking Errors')
        self.axes['error'].legend(loc='upper right', fontsize=8)
        self.axes['error'].grid(True, alpha=0.3)

        # Velocity lines
        self.lines['vel_u'], = self.axes['velocity'].plot(
            [], [], 'r-', linewidth=1.5, label='u (surge)'
        )
        self.lines['vel_v'], = self.axes['velocity'].plot(
            [], [], 'g-', linewidth=1.5, label='v (sway)'
        )
        self.lines['vel_w'], = self.axes['velocity'].plot(
            [], [], 'b-', linewidth=1.5, label='w (heave)'
        )
        self.axes['velocity'].set_title('Velocity')
        self.axes['velocity'].legend(loc='upper right', fontsize=8)
        self.axes['velocity'].grid(True, alpha=0.3)

        # Action lines
        self.lines['act_0'], = self.axes['action'].plot(
            [], [], 'r-', linewidth=1.5, label='a[0] (thrust)'
        )
        self.lines['act_1'], = self.axes['action'].plot(
            [], [], 'g-', linewidth=1.5, label='a[1] (rudder)'
        )
        self.lines['act_2'], = self.axes['action'].plot(
            [], [], 'b-', linewidth=1.5, label='a[2] (elevator)'
        )
        self.axes['action'].set_title('RL Actions')
        self.axes['action'].legend(loc='upper right', fontsize=8)
        self.axes['action'].grid(True, alpha=0.3)
        self.axes['action'].set_ylim([-1.2, 1.2])

        # Actuator lines
        self.lines['thrust'], = self.axes['actuator'].plot(
            [], [], 'r-', linewidth=1.5, label='Thrust'
        )
        self.lines['rudder'], = self.axes['actuator'].plot(
            [], [], 'g-', linewidth=1.5, label='Rudder [deg]'
        )
        self.lines['elevator'], = self.axes['actuator'].plot(
            [], [], 'b-', linewidth=1.5, label='Elevator [deg]'
        )
        self.axes['actuator'].set_title('Actuators')
        self.axes['actuator'].legend(loc='upper right', fontsize=8)
        self.axes['actuator'].grid(True, alpha=0.3)

        # Metrics panel
        self.axes['metrics'].axis('off')
        self.lines['metrics_text'] = self.axes['metrics'].text(
            0.05, 0.95, '', transform=self.axes['metrics'].transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace'
        )

    def _update_render_plots(self, env):
        """Update all render subplots with current data."""
        if len(self.history) < 2:
            return

        data = self.history.to_arrays()
        times = data['time']

        # Update 3D plot
        self._update_3d_render(env, data)

        # Update error plot
        errors = data['errors']
        self.lines['cross_track'].set_data(times, errors[:, 0])
        self.lines['heading'].set_data(times, errors[:, 1])
        self._autoscale_axis(self.axes['error'], times, errors[:, :2])

        # Update velocity plot
        velocities = data['velocity']
        self.lines['vel_u'].set_data(times, velocities[:, 0])
        self.lines['vel_v'].set_data(times, velocities[:, 1])
        self.lines['vel_w'].set_data(times, velocities[:, 2])
        self._autoscale_axis(self.axes['velocity'], times, velocities)

        # Update action plot
        actions = data['action']
        if actions.shape[1] >= 3:
            self.lines['act_0'].set_data(times, actions[:, 0])
            self.lines['act_1'].set_data(times, actions[:, 1])
            self.lines['act_2'].set_data(times, actions[:, 2])
        elif actions.shape[1] == 2:
            self.lines['act_0'].set_data(times, np.zeros_like(times))
            self.lines['act_1'].set_data(times, actions[:, 0])
            self.lines['act_2'].set_data(times, actions[:, 1])
        self.axes['action'].set_xlim([times[0], times[-1]])

        # Update actuator plot
        actuators = data['actuators']
        # Normalize thrust for display, convert angles to degrees
        thrust_display = actuators[:, 0] / 100 if np.max(np.abs(actuators[:, 0])) > 10 else actuators[:, 0]
        self.lines['thrust'].set_data(times, thrust_display)
        self.lines['rudder'].set_data(times, np.rad2deg(actuators[:, 1]))
        self.lines['elevator'].set_data(times, np.rad2deg(actuators[:, 2]))
        self._autoscale_axis(self.axes['actuator'], times,
                            np.column_stack([thrust_display, np.rad2deg(actuators[:, 1:3])]))

        # Update metrics panel
        self._update_metrics_panel(env, data)

    def _update_3d_render(self, env, data):
        """Update 3D subplot with trajectory, ocean cube, and sonar."""
        ax = self.axes['3d']
        colors = self.config.colors

        # Always redraw static elements on first render OR if axis was cleared
        if not self._static_drawn:
            ax.clear()
            ax.set_title('3D Trajectory with Sonar')
            ax.set_xlabel('North [m]')
            ax.set_ylabel('East [m]')
            ax.set_zlabel('Depth [m]')

            # Get bounds and draw ocean cube (based on path, not trajectory)
            bounds = self._get_path_bounds_negative(env)
            self._draw_ocean_cube_negative(ax, bounds)

            # Draw path (using negative z)
            if hasattr(env, 'path') and env.path is not None:
                self._draw_path_3d_negative(ax, env.path, colors['path'])

            # Draw obstacles (using negative z directly)
            if hasattr(env, 'obstacles') and env.obstacles:
                for obs in env.obstacles:
                    self._draw_obstacle_sphere(ax, obs, colors['obstacle'])

            # Re-init trajectory line after clear
            self.lines['trajectory'], = ax.plot3D(
                [], [], [], color=colors['trajectory'], linewidth=2, label='Trajectory'
            )

            # Set explicit axis limits (only 3m above water)
            ax.set_xlim(bounds['x'])
            ax.set_ylim(bounds['y'])
            ax.set_zlim(bounds['z'])

            ax.legend(loc='upper right', fontsize=8)
            self._static_drawn = True

        # Update trajectory (using negative z directly)
        positions = data['position']
        if len(positions) > 0:
            self.lines['trajectory'].set_data_3d(
                positions[:, 0], positions[:, 1], positions[:, 2]
            )

        # Draw current vehicle position
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            # Remove old marker if exists
            if 'vehicle_marker' in self.lines and self.lines['vehicle_marker'] is not None:
                try:
                    self.lines['vehicle_marker'].remove()
                except:
                    pass
            self.lines['vehicle_marker'] = ax.scatter(
                [pos[0]], [pos[1]], [pos[2]],
                c=colors['vehicle'], s=150, marker='o',
                edgecolors='white', linewidths=2, zorder=10
            )

            # Draw sonar beams
            self._draw_sonar_beams_3d(ax, env)

    def _draw_obstacle_sphere(self, ax, obs, color: str):
        """Draw a single obstacle sphere using negative z."""
        pos = obs.position
        r = obs.radius

        u = np.linspace(0, 2 * np.pi, 15)
        v = np.linspace(0, np.pi, 10)
        x = pos[0] + r * np.outer(np.cos(u), np.sin(v))
        y = pos[1] + r * np.outer(np.sin(u), np.sin(v))
        z = pos[2] + r * np.outer(np.ones_like(u), np.cos(v))

        ax.plot_surface(x, y, z, color=color, alpha=0.4, shade=True)

    def _draw_sonar_beams_3d(self, ax, env):
        """Draw sonar beams showing obstacle detection."""
        if not hasattr(env, 'sensor_system') or env.sensor_system is None:
            return
        if not hasattr(env, 'vehicle') or env.vehicle is None:
            return

        ss = env.sensor_system
        vehicle = env.vehicle
        colors = self.config.colors

        # Get sensor readings
        readings = ss.get_sensor_readings()
        if readings is None:
            return

        pos = vehicle.position
        heading = vehicle.heading
        pitch = vehicle.pitch
        sonar_range = ss.sonar_range

        # Remove old sonar lines
        if 'sonar_lines' in self.lines:
            for line in self.lines['sonar_lines']:
                line.remove()
        self.lines['sonar_lines'] = []

        # Draw subset of beams (for performance)
        h_indices = np.linspace(0, ss.sensor_suite[0]-1, 5, dtype=int)
        v_indices = np.linspace(0, ss.sensor_suite[1]-1, 3, dtype=int)

        for i in h_indices:
            alpha = heading + ss.sectors_horizontal[i]
            for j in v_indices:
                beta = pitch + ss.sectors_vertical[j]
                closeness = readings[j, i]

                # Calculate beam endpoint
                distance = sonar_range * (1 - closeness) if closeness > 0.01 else sonar_range
                cos_beta = np.cos(beta)
                end_x = pos[0] + distance * np.cos(alpha) * cos_beta
                end_y = pos[1] + distance * np.sin(alpha) * cos_beta
                end_z = pos[2] - distance * np.sin(beta)

                # Color based on detection
                color = colors['sonar_hit'] if closeness > 0.1 else colors['sonar_clear']
                alpha_val = 0.3 + 0.5 * closeness

                line, = ax.plot3D(
                    [pos[0], end_x], [pos[1], end_y], [pos[2], end_z],
                    color=color, alpha=alpha_val, linewidth=1
                )
                self.lines['sonar_lines'].append(line)

    def _update_metrics_panel(self, env, data):
        """Update the metrics text panel."""
        step = len(self.history)
        current_time = data['time'][-1] if len(data['time']) > 0 else 0

        # Position
        pos = data['position'][-1] if len(data['position']) > 0 else [0, 0, 0]

        # Errors
        errors = data['errors'][-1] if len(data['errors']) > 0 else [0, 0, 0]

        # Cumulative reward
        cum_reward = data['cumulative_reward'][-1] if len(data['cumulative_reward']) > 0 else 0

        # Velocity magnitude
        vel = data['velocity'][-1] if len(data['velocity']) > 0 else [0, 0, 0]
        speed = np.linalg.norm(vel)

        metrics_text = (
            f"{'='*32}\n"
            f"  PERFORMANCE METRICS\n"
            f"{'='*32}\n"
            f"  Step:        {step:6d}\n"
            f"  Time:        {current_time:6.1f} s\n"
            f"  Reward:      {cum_reward:8.2f}\n"
            f"{'-'*32}\n"
            f"  Position (NED):\n"
            f"    N: {pos[0]:8.2f} m\n"
            f"    E: {pos[1]:8.2f} m\n"
            f"    D: {pos[2]:8.2f} m\n"
            f"{'-'*32}\n"
            f"  Speed:       {speed:6.2f} m/s\n"
            f"  Cross-track: {abs(errors[0]):6.2f} m\n"
            f"  Heading err: {np.rad2deg(errors[1]):6.2f} deg\n"
            f"{'='*32}"
        )

        self.lines['metrics_text'].set_text(metrics_text)

    # =========================================================================
    # 3. Rollout Results Visualization
    # =========================================================================

    def plot_rollout_results(
        self,
        save_dir: Optional[str] = None,
        show: bool = True
    ) -> Dict[str, plt.Figure]:
        """
        Plot comprehensive rollout results after episode completion.

        Generates and optionally saves:
        - trajectory_3d.png: 3D path visualization
        - state_history.png: Position, velocity, attitude over time
        - control_history.png: Actions and actuators over time
        - error_history.png: Tracking errors over time
        - performance_summary.png: Key metrics summary

        Args:
            save_dir: Directory to save figures (creates if not exists)
            show: Whether to display figures

        Returns:
            Dictionary of figure objects
        """
        if len(self.history) < 2:
            print("Warning: Not enough data to plot rollout results")
            return {}

        data = self.history.to_arrays()
        figures = {}

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        # 1. 3D Trajectory
        fig_traj = self._plot_trajectory_3d(data)
        figures['trajectory_3d'] = fig_traj
        if save_dir:
            fig_traj.savefig(os.path.join(save_dir, 'trajectory_3d.png'), dpi=150)

        # 2. State History
        fig_state = self._plot_state_history(data)
        figures['state_history'] = fig_state
        if save_dir:
            fig_state.savefig(os.path.join(save_dir, 'state_history.png'), dpi=150)

        # 3. Control History
        fig_control = self._plot_control_history(data)
        figures['control_history'] = fig_control
        if save_dir:
            fig_control.savefig(os.path.join(save_dir, 'control_history.png'), dpi=150)

        # 4. Error History
        fig_error = self._plot_error_history(data)
        figures['error_history'] = fig_error
        if save_dir:
            fig_error.savefig(os.path.join(save_dir, 'error_history.png'), dpi=150)

        # 5. Performance Summary
        fig_perf = self._plot_performance_summary(data)
        figures['performance_summary'] = fig_perf
        if save_dir:
            fig_perf.savefig(os.path.join(save_dir, 'performance_summary.png'), dpi=150)

        if save_dir:
            print(f"Saved {len(figures)} figures to: {save_dir}")

        if show:
            plt.show()

        return figures

    def _plot_trajectory_3d(self, data: Dict, env=None) -> plt.Figure:
        """Plot 3D trajectory with ocean cube, reference path, and start/end markers."""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        positions = data['position']
        colors = self.config.colors

        # Calculate bounds from BOTH trajectory and reference path
        margin = 20

        # Start with trajectory bounds
        x_min, x_max = positions[:, 0].min(), positions[:, 0].max()
        y_min, y_max = positions[:, 1].min(), positions[:, 1].max()
        z_min = positions[:, 2].min() - 10  # 10m margin below deepest point
        z_max = 10  # Default

        # Expand bounds to include reference path (critical fix!)
        if self.history.path_waypoints is not None:
            wps = self.history.path_waypoints
            x_min = min(x_min, wps[:, 0].min())
            x_max = max(x_max, wps[:, 0].max())
            y_min = min(y_min, wps[:, 1].min())
            y_max = max(y_max, wps[:, 1].max())
            z_min = min(z_min, wps[:, 2].min() - 10)

        # Also sample path points for more accurate bounds (path may curve beyond waypoints)
        if self.history.reference_path is not None:
            path = self.history.reference_path
            if hasattr(path, 'length') and hasattr(path, '__call__'):
                try:
                    u_vals = np.linspace(0, path.length, 200)
                    path_points = np.array([path(u) for u in u_vals])
                    x_min = min(x_min, path_points[:, 0].min())
                    x_max = max(x_max, path_points[:, 0].max())
                    y_min = min(y_min, path_points[:, 1].min())
                    y_max = max(y_max, path_points[:, 1].max())
                    z_min = min(z_min, path_points[:, 2].min() - 10)
                except Exception:
                    pass

        bounds = {
            'x': (x_min - margin, x_max + margin),
            'y': (y_min - margin, y_max + margin),
            'z': (z_min, z_max)
        }

        # Draw ocean cube
        self._draw_ocean_cube_negative(ax, bounds)

        # Draw reference path (if available)
        if self.history.reference_path is not None:
            path = self.history.reference_path
            # Sample path densely
            if hasattr(path, 'length') and hasattr(path, '__call__'):
                try:
                    u_vals = np.linspace(0, path.length, 200)
                    path_points = np.array([path(u) for u in u_vals])
                    ax.plot3D(path_points[:, 0], path_points[:, 1], path_points[:, 2],
                             color=colors['path'], linestyle='--', linewidth=2.5,
                             alpha=0.8, label='Reference Path')
                except Exception as e:
                    print(f"Warning: Could not sample path: {e}")

            # Draw waypoints
            if self.history.path_waypoints is not None:
                wps = self.history.path_waypoints
                ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2],
                            color=colors['path'], s=80, marker='^',
                            edgecolors='white', linewidths=1.5,
                            alpha=0.9, label='Waypoints')
                # Print waypoint z values for debugging
                print(f"  Reference path waypoints z: min={wps[:, 2].min():.2f}, max={wps[:, 2].max():.2f}")

        # Draw actual trajectory
        ax.plot3D(positions[:, 0], positions[:, 1], positions[:, 2],
                 color=colors['trajectory'], linewidth=2, label='Actual Trajectory')

        # Print trajectory z values for debugging
        print(f"  Actual trajectory z: min={positions[:, 2].min():.2f}, max={positions[:, 2].max():.2f}")

        # Start and end markers
        ax.scatter(*positions[0], c=colors['start'], s=150, marker='o',
                  edgecolors='white', linewidths=2, label='Start')
        ax.scatter(*positions[-1], c=colors['goal'], s=150, marker='x',
                  linewidths=3, label='End')

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')
        ax.set_title('3D Trajectory Comparison (Reference vs Actual)')

        # Set explicit axis limits
        ax.set_xlim(bounds['x'])
        ax.set_ylim(bounds['y'])
        ax.set_zlim(bounds['z'])

        ax.legend(loc='upper left')

        plt.tight_layout()
        return fig

    def _plot_state_history(self, data: Dict) -> plt.Figure:
        """Plot state variables over time."""
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        times = data['time']

        # Position
        ax = axes[0]
        ax.plot(times, data['position'][:, 0], 'r-', label='N')
        ax.plot(times, data['position'][:, 1], 'g-', label='E')
        ax.plot(times, data['position'][:, 2], 'b-', label='D')
        ax.set_ylabel('Position [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Position')

        # Velocity
        ax = axes[1]
        ax.plot(times, data['velocity'][:, 0], 'r-', label='u')
        ax.plot(times, data['velocity'][:, 1], 'g-', label='v')
        ax.plot(times, data['velocity'][:, 2], 'b-', label='w')
        ax.set_ylabel('Velocity [m/s]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Velocity')

        # Attitude
        ax = axes[2]
        ax.plot(times, np.rad2deg(data['attitude'][:, 0]), 'r-', label='Roll')
        ax.plot(times, np.rad2deg(data['attitude'][:, 1]), 'g-', label='Pitch')
        ax.plot(times, np.rad2deg(data['attitude'][:, 2]), 'b-', label='Yaw')
        ax.set_ylabel('Attitude [deg]')
        ax.set_xlabel('Time [s]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Attitude')

        fig.suptitle('State History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def _plot_control_history(self, data: Dict) -> plt.Figure:
        """Plot control inputs and actuator states."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        times = data['time']

        # Actions
        ax = axes[0]
        actions = data['action']
        if actions.shape[1] >= 3:
            ax.plot(times, actions[:, 0], 'r-', label='a[0] thrust')
            ax.plot(times, actions[:, 1], 'g-', label='a[1] rudder')
            ax.plot(times, actions[:, 2], 'b-', label='a[2] elevator')
        elif actions.shape[1] == 2:
            ax.plot(times, actions[:, 0], 'g-', label='a[0] rudder')
            ax.plot(times, actions[:, 1], 'b-', label='a[1] elevator')
        ax.set_ylabel('Action [-1, 1]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('RL Actions')
        ax.set_ylim([-1.2, 1.2])

        # Actuators
        ax = axes[1]
        actuators = data['actuators']
        ax.plot(times, actuators[:, 0], 'r-', label='Thrust')
        ax.plot(times, np.rad2deg(actuators[:, 1]), 'g-', label='Rudder [deg]')
        ax.plot(times, np.rad2deg(actuators[:, 2]), 'b-', label='Elevator [deg]')
        ax.set_ylabel('Actuator Value')
        ax.set_xlabel('Time [s]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Actuator States')

        fig.suptitle('Control History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def _plot_error_history(self, data: Dict) -> plt.Figure:
        """Plot tracking errors over time."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        times = data['time']
        errors = data['errors']

        # Cross-track error
        ax = axes[0]
        ax.plot(times, errors[:, 0], 'r-', linewidth=1.5)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.fill_between(times, 0, errors[:, 0], alpha=0.3, color='r')
        ax.set_ylabel('Cross-track Error [m]')
        ax.grid(True, alpha=0.3)
        ax.set_title('Cross-track Error')

        # Heading and pitch errors
        ax = axes[1]
        ax.plot(times, np.rad2deg(errors[:, 1]), 'b-', linewidth=1.5, label='Heading')
        ax.plot(times, np.rad2deg(errors[:, 2]), 'g-', linewidth=1.5, label='Pitch')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_ylabel('Error [deg]')
        ax.set_xlabel('Time [s]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_title('Heading & Pitch Errors')

        fig.suptitle('Tracking Error History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def _plot_performance_summary(self, data: Dict) -> plt.Figure:
        """Plot performance metrics summary."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        times = data['time']

        # Cumulative reward
        ax = axes[0, 0]
        ax.plot(times, data['cumulative_reward'], 'g-', linewidth=2)
        ax.fill_between(times, 0, data['cumulative_reward'], alpha=0.3, color='g')
        ax.set_ylabel('Cumulative Reward')
        ax.set_xlabel('Time [s]')
        ax.set_title('Reward Accumulation')
        ax.grid(True, alpha=0.3)

        # Speed
        ax = axes[0, 1]
        speed = np.linalg.norm(data['velocity'], axis=1)
        ax.plot(times, speed, 'b-', linewidth=1.5)
        ax.axhline(y=np.mean(speed), color='r', linestyle='--', label=f'Mean: {np.mean(speed):.2f}')
        ax.set_ylabel('Speed [m/s]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Speed Profile')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Error statistics (box plot style)
        ax = axes[1, 0]
        error_data = [
            np.abs(data['errors'][:, 0]),  # Cross-track
            np.abs(np.rad2deg(data['errors'][:, 1])),  # Heading
        ]
        bp = ax.boxplot(error_data, labels=['Cross-track [m]', 'Heading [deg]'])
        ax.set_title('Error Distribution')
        ax.grid(True, alpha=0.3, axis='y')

        # Summary statistics text
        ax = axes[1, 1]
        ax.axis('off')

        total_time = times[-1] - times[0]
        total_distance = np.sum(np.linalg.norm(np.diff(data['position'], axis=0), axis=1))
        mean_speed = total_distance / total_time if total_time > 0 else 0
        mean_cross_track = np.mean(np.abs(data['errors'][:, 0]))
        max_cross_track = np.max(np.abs(data['errors'][:, 0]))
        final_reward = data['cumulative_reward'][-1]

        summary = (
            f"{'='*35}\n"
            f"  EPISODE SUMMARY\n"
            f"{'='*35}\n"
            f"  Duration:        {total_time:.1f} s\n"
            f"  Total Steps:     {len(times)}\n"
            f"  Total Distance:  {total_distance:.1f} m\n"
            f"  Mean Speed:      {mean_speed:.2f} m/s\n"
            f"  Final Reward:    {final_reward:.2f}\n"
            f"{'='*35}\n"
            f"  TRACKING PERFORMANCE\n"
            f"{'='*35}\n"
            f"  Mean Cross-track Error: {mean_cross_track:.3f} m\n"
            f"  Max Cross-track Error:  {max_cross_track:.3f} m\n"
            f"{'='*35}"
        )
        ax.text(0.05, 0.95, summary, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray'))
        ax.set_title('Summary Statistics')

        fig.suptitle('Performance Summary', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    # =========================================================================
    # Helper Methods: Drawing Primitives
    # =========================================================================

    def _draw_path_3d(self, ax, path, color: str, n_samples: int = 200):
        """Draw path in 3D axis.

        Note: Path waypoints use negative z for depth (NED convention where
        z positive is down, but waypoints stored as negative).
        We convert to positive depth for visualization consistency.
        """
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            # QPMI or similar path - sample densely
            try:
                u_vals = np.linspace(0, path.length, n_samples)
                points = np.array([path(u) for u in u_vals])
                # Convert negative z to positive depth
                z_display = -points[:, 2]  # Negate to get positive depth
                ax.plot3D(points[:, 0], points[:, 1], z_display,
                         color=color, linestyle='--', linewidth=2, alpha=0.7,
                         label='Reference Path')
            except:
                pass

        # Draw waypoints
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            # Convert negative z to positive depth
            z_display = -wps[:, 2]
            ax.scatter3D(wps[:, 0], wps[:, 1], z_display,
                        color=color, s=50, marker='^', alpha=0.8,
                        edgecolors='white', linewidths=1)

    def _draw_path_2d(self, ax, path, color: str, view: str = 'xy', n_samples: int = 200):
        """Draw path in 2D axis."""
        idx1, idx2 = (0, 1) if view == 'xy' else (0, 2)

        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u_vals = np.linspace(0, path.length, n_samples)
                points = np.array([path(u) for u in u_vals])
                ax.plot(points[:, idx1], points[:, idx2],
                       color=color, linestyle='--', linewidth=2, alpha=0.7,
                       label='Reference Path')
            except:
                pass

        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            ax.scatter(wps[:, idx1], wps[:, idx2],
                      color=color, s=50, marker='^', alpha=0.8)

    def _draw_obstacles_3d(self, ax, obstacles, color: str):
        """Draw spherical obstacles in 3D.

        Obstacles use negative z for depth, convert to positive.
        """
        for obs in obstacles:
            pos = obs.position
            r = obs.radius

            # Convert negative z to positive depth
            z_center = -pos[2] if pos[2] <= 0 else pos[2]

            # Create sphere mesh
            u = np.linspace(0, 2 * np.pi, 15)
            v = np.linspace(0, np.pi, 10)
            x = pos[0] + r * np.outer(np.cos(u), np.sin(v))
            y = pos[1] + r * np.outer(np.sin(u), np.sin(v))
            z = z_center + r * np.outer(np.ones_like(u), np.cos(v))

            ax.plot_surface(x, y, z, color=color, alpha=0.4, shade=True)

    def _draw_terrain_3d(self, ax, terrain, color: str = None, alpha: float = 0.7):
        """
        Draw realistic terrain surface in 3D with proper seafloor appearance.

        Uses sandy/rocky brown colormap for realistic ocean floor.
        """
        try:
            # Get terrain data
            nx, ny = terrain.terrain_data.shape
            x = np.linspace(terrain.x_min, terrain.x_max, nx)
            y = np.linspace(terrain.y_min, terrain.y_max, ny)
            X, Y = np.meshgrid(x, y)
            Z = terrain.terrain_data.T

            # Create seafloor colormap (sandy brown to rocky gray)
            from matplotlib.colors import LinearSegmentedColormap

            seafloor_colors = [
                '#8B7355',  # Light sandy brown (shallow)
                '#6B5344',  # Medium brown
                '#4A3C31',  # Dark brown
                '#3D3D3D',  # Dark gray (deep rock)
                '#2F2F2F',  # Very dark (deepest)
            ]
            seafloor_cmap = LinearSegmentedColormap.from_list('seafloor', seafloor_colors)

            # Normalize depths for colormap
            z_min, z_max = Z.min(), Z.max()
            norm = Normalize(vmin=z_min, vmax=z_max)

            # Plot terrain surface
            surf = ax.plot_surface(
                X, Y, Z,
                cmap=seafloor_cmap,
                alpha=alpha,
                linewidth=0,
                antialiased=True,
                shade=True,
                norm=norm,
                zorder=5
            )

            # Add subtle contour lines for depth perception
            try:
                contour_levels = np.linspace(z_min, z_max, 6)
                ax.contour(X, Y, Z, levels=contour_levels, colors='#1a1a1a',
                          linewidths=0.3, alpha=0.3)
            except:
                pass

        except Exception as e:
            pass

    def _draw_terrain_profile(self, ax, terrain):
        """Draw terrain profile (XZ slice) with realistic seafloor appearance."""
        try:
            x = np.linspace(terrain.x_min, terrain.x_max, 100)
            y_mid = (terrain.y_min + terrain.y_max) / 2
            z = np.array([terrain.get_depth_at_position(xi, y_mid) for xi in x])

            # Create gradient fill for seafloor
            # Darker at bottom, lighter at top
            z_max = max(z) + 10
            ax.fill_between(x, z, z_max,
                           color='#4a5568',  # Dark gray for rock
                           alpha=0.6)

            # Add sand/sediment layer on top
            ax.fill_between(x, z, z + 2,
                           color='#d4a574',  # Sandy brown
                           alpha=0.4)

            # Seafloor outline
            ax.plot(x, z, color='#2d3748', linewidth=1.5, alpha=0.8)

            # Add some texture with subtle variations
            z_noise = z + 0.5 * np.sin(x * 0.2)
            ax.plot(x, z_noise, color='#718096', linewidth=0.5, alpha=0.3)

        except:
            pass

    def _draw_current_field_2d(self, ax, current, resolution: float = 8.0):
        """
        Draw realistic ocean current vector field in 2D.

        Features:
        - Streamlines for flow visualization
        - Color-coded by speed
        - Arrow density based on current strength
        """
        try:
            if hasattr(current, 'get_field'):
                X, Y, U, V, speed = current.get_field(resolution=resolution)

                # Skip if no significant current
                max_speed = np.max(speed)
                if max_speed < 0.01:
                    ax.text(0.5, 0.5, 'No Current', transform=ax.transAxes,
                           ha='center', va='center', fontsize=10, alpha=0.5)
                    return

                # Draw streamlines for smooth flow visualization
                try:
                    # Create finer grid for streamlines
                    x_fine = np.linspace(X.min(), X.max(), 50)
                    y_fine = np.linspace(Y.min(), Y.max(), 50)
                    X_fine, Y_fine = np.meshgrid(x_fine, y_fine)

                    # Interpolate to finer grid
                    from scipy.interpolate import RegularGridInterpolator
                    interp_U = RegularGridInterpolator(
                        (X[0, :], Y[:, 0]), U.T, method='linear', bounds_error=False, fill_value=0
                    )
                    interp_V = RegularGridInterpolator(
                        (X[0, :], Y[:, 0]), V.T, method='linear', bounds_error=False, fill_value=0
                    )

                    points = np.column_stack([X_fine.ravel(), Y_fine.ravel()])
                    U_fine = interp_U(points).reshape(X_fine.shape)
                    V_fine = interp_V(points).reshape(X_fine.shape)
                    speed_fine = np.sqrt(U_fine**2 + V_fine**2)

                    # Streamplot with color by speed
                    strm = ax.streamplot(
                        x_fine, y_fine, U_fine, V_fine,
                        color=speed_fine,
                        cmap='YlGnBu',         # Water-like colormap
                        density=1.5,
                        linewidth=1 + speed_fine / max_speed,
                        arrowsize=1.2,
                        arrowstyle='->',
                    )
                    plt.colorbar(strm.lines, ax=ax, label='Current Speed [m/s]',
                                shrink=0.6, pad=0.02)

                except ImportError:
                    # Fallback to quiver if scipy not available
                    self._draw_current_quiver(ax, X, Y, U, V, speed, max_speed)

            elif hasattr(current, 'get_velocity'):
                # Simple current - show uniform arrows
                self._draw_simple_current(ax, current)

        except Exception as e:
            pass

    def _draw_current_quiver(self, ax, X, Y, U, V, speed, max_speed):
        """Draw current as quiver plot (fallback)."""
        # Subsample for cleaner visualization
        skip = max(1, X.shape[0] // 15)

        # Normalize arrow lengths
        magnitude = np.sqrt(U**2 + V**2) + 1e-6
        U_norm = U / magnitude
        V_norm = V / magnitude

        q = ax.quiver(
            X[::skip, ::skip], Y[::skip, ::skip],
            U_norm[::skip, ::skip], V_norm[::skip, ::skip],
            speed[::skip, ::skip],
            cmap='YlGnBu',
            alpha=0.7,
            scale=20,
            width=0.004,
            headwidth=4,
            headlength=5
        )
        plt.colorbar(q, ax=ax, label='Current Speed [m/s]', shrink=0.6)

    def _draw_simple_current(self, ax, current):
        """Draw simple uniform current visualization."""
        try:
            # Sample current at center
            test_state = np.array([0, 0, -25, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            vel = current(test_state)[:3]
            speed = np.linalg.norm(vel[:2])

            if speed > 0.01:
                # Draw single arrow representing mean current
                ax.annotate(
                    '', xy=(vel[0]*20, vel[1]*20), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='#0891b2', lw=2)
                )
                ax.text(0.02, 0.98, f'Current: {speed:.2f} m/s',
                       transform=ax.transAxes, fontsize=9,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        except:
            pass

    def _draw_sonar_range_3d(self, ax, pos, sonar_range):
        """Draw sonar detection range as a semi-transparent sphere."""
        # Draw as circle in XY plane for simplicity
        theta = np.linspace(0, 2*np.pi, 50)
        x = pos[0] + sonar_range * np.cos(theta)
        y = pos[1] + sonar_range * np.sin(theta)
        z = np.full_like(theta, pos[2])
        ax.plot3D(x, y, z, 'c--', alpha=0.4, linewidth=1)

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def _set_axes_equal_3d(self, ax):
        """Set equal aspect ratio for 3D axes."""
        try:
            limits = np.array([
                ax.get_xlim3d(),
                ax.get_ylim3d(),
                ax.get_zlim3d()
            ])
            center = np.mean(limits, axis=1)
            max_range = np.max(np.abs(limits[:, 1] - limits[:, 0])) / 2

            ax.set_xlim3d([center[0] - max_range, center[0] + max_range])
            ax.set_ylim3d([center[1] - max_range, center[1] + max_range])
            ax.set_zlim3d([center[2] - max_range, center[2] + max_range])
        except:
            pass

    def _autoscale_axis(self, ax, x_data, y_data, padding: float = 0.1):
        """Auto-scale axis limits with padding."""
        if len(x_data) < 2:
            return

        ax.set_xlim([x_data[0], x_data[-1]])

        y_min, y_max = y_data.min(), y_data.max()
        y_range = y_max - y_min
        pad = max(y_range * padding, 0.1)
        ax.set_ylim([y_min - pad, y_max + pad])

    def _fig_to_array(self) -> np.ndarray:
        """Convert matplotlib figure to RGB numpy array."""
        self.fig.canvas.draw()

        # Get the RGBA buffer from the figure
        # Different methods for different backends
        try:
            # Try the newer method first (matplotlib >= 3.8)
            buf = np.asarray(self.fig.canvas.buffer_rgba())
            rgb = buf[:, :, :3].copy()  # Drop alpha channel and COPY
        except AttributeError:
            try:
                # Try tostring_rgb (older matplotlib)
                buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
                width, height = self.fig.canvas.get_width_height()
                rgb = buf.reshape(height, width, 3).copy()  # COPY
            except AttributeError:
                # Final fallback using print_to_buffer
                from io import BytesIO
                buf = BytesIO()
                self.fig.savefig(buf, format='png', dpi=80)
                buf.seek(0)
                from PIL import Image
                img = Image.open(buf)
                rgb = np.array(img)[:, :, :3]  # This creates a new array

        return rgb

    # =========================================================================
    # Public Interface Methods
    # =========================================================================

    def update(self, env, action: np.ndarray = None):
        """
        Update history with current environment state.

        Call this after each env.step() if you want to use plot_rollout_results().

        Args:
            env: AUVEnv instance
            action: Action taken (optional, will use zeros if not provided)
        """
        if action is None:
            action = np.zeros(3)
        self.history.update(env, action)

    def reset(self):
        """Reset visualization state and history."""
        self.history.reset()
        self._static_drawn = False

        if 'sonar_lines' in self.lines:
            self.lines['sonar_lines'] = []

    def close(self):
        """Close all figures and cleanup."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.axes = {}
            self.lines = {}

        if self.render_mode == 'human':
            plt.ioff()


# =============================================================================
# Convenience Functions
# =============================================================================

def plot_environment(env, save_path: Optional[str] = None, **kwargs) -> plt.Figure:
    """
    Quick function to visualize environment initial state.

    Args:
        env: AUVEnv instance (after reset)
        save_path: Optional path to save figure
        **kwargs: Additional arguments for plot_initial_state

    Returns:
        matplotlib Figure
    """
    viz = AUVVisualizer()
    return viz.plot_initial_state(env, save_path=save_path, **kwargs)


def create_visualizer(render_mode: str = 'human', **kwargs) -> AUVVisualizer:
    """
    Create a visualizer instance.

    Args:
        render_mode: 'human' or 'rgb_array'
        **kwargs: Additional configuration

    Returns:
        AUVVisualizer instance
    """
    return AUVVisualizer(render_mode=render_mode, **kwargs)

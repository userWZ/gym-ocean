"""
Vehicle visualization component.

Renders AUV vehicles in 2D and 3D views with:
- Vehicle body shape
- Heading indicator
- Velocity vector
- Trajectory trail
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrow, Circle
from mpl_toolkits.mplot3d import Axes3D


class VehicleRenderer:
    """
    Renders AUV vehicle in visualization.

    Handles:
    - Vehicle body shape (simplified 2D/3D representation)
    - Heading direction indicator
    - Velocity vector
    - Historical trajectory
    """

    DEFAULT_CONFIG = {
        'vehicle_color': '#f59e0b',       # Orange
        'trajectory_color': '#dc2626',     # Red
        'velocity_color': '#3b82f6',       # Blue
        'vehicle_length': 2.0,             # meters
        'vehicle_width': 0.8,              # meters
        'trajectory_max_points': 500,
        'trajectory_linewidth': 2.0,
        'show_velocity': True,
        'velocity_scale': 2.0,
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize vehicle renderer.

        Args:
            config: Configuration dictionary
        """
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.trajectory_history: List[np.ndarray] = []

    def reset(self) -> None:
        """Reset trajectory history."""
        self.trajectory_history.clear()

    def update(self, position: np.ndarray) -> None:
        """
        Update trajectory history.

        Args:
            position: Current vehicle position [x, y, z]
        """
        self.trajectory_history.append(position.copy())

        # Limit history size
        max_points = self.config['trajectory_max_points']
        if len(self.trajectory_history) > max_points:
            self.trajectory_history = self.trajectory_history[-max_points:]

    def draw_3d(
        self,
        ax: Axes3D,
        position: np.ndarray,
        attitude: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        **kwargs
    ) -> None:
        """
        Draw vehicle in 3D view.

        Args:
            ax: Matplotlib 3D axis
            position: Vehicle position [x, y, z]
            attitude: Vehicle attitude [roll, pitch, yaw]
            velocity: Optional velocity vector [vx, vy, vz]
        """
        # Draw vehicle marker
        ax.scatter(
            position[0], position[1], position[2],
            c=self.config['vehicle_color'],
            s=200,
            marker='o',
            edgecolors='white',
            linewidths=2,
            label='Vehicle',
            zorder=10
        )

        # Draw heading arrow
        yaw = attitude[2]
        arrow_length = self.config['vehicle_length'] * 2
        dx = arrow_length * np.cos(yaw)
        dy = arrow_length * np.sin(yaw)
        dz = 0

        ax.quiver(
            position[0], position[1], position[2],
            dx, dy, dz,
            color=self.config['vehicle_color'],
            arrow_length_ratio=0.3,
            alpha=0.8
        )

        # Draw velocity vector
        if velocity is not None and self.config['show_velocity']:
            scale = self.config['velocity_scale']
            ax.quiver(
                position[0], position[1], position[2],
                velocity[0] * scale, velocity[1] * scale, velocity[2] * scale,
                color=self.config['velocity_color'],
                arrow_length_ratio=0.3,
                alpha=0.6
            )

        # Draw trajectory
        if len(self.trajectory_history) > 1:
            traj = np.array(self.trajectory_history)
            ax.plot3D(
                traj[:, 0], traj[:, 1], traj[:, 2],
                color=self.config['trajectory_color'],
                linewidth=self.config['trajectory_linewidth'],
                alpha=0.7,
                label='Trajectory'
            )

    def draw_top_view(
        self,
        ax: plt.Axes,
        position: np.ndarray,
        attitude: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        **kwargs
    ) -> None:
        """
        Draw vehicle in top-down (XY) view.

        Args:
            ax: Matplotlib 2D axis
            position: Vehicle position [x, y, z]
            attitude: Vehicle attitude [roll, pitch, yaw]
            velocity: Optional velocity vector
        """
        x, y = position[0], position[1]
        yaw = attitude[2]

        # Draw vehicle body as arrow/triangle
        self._draw_vehicle_body_2d(ax, x, y, yaw)

        # Draw velocity vector
        if velocity is not None and self.config['show_velocity']:
            scale = self.config['velocity_scale']
            ax.arrow(
                x, y,
                velocity[0] * scale, velocity[1] * scale,
                head_width=0.5,
                head_length=0.3,
                fc=self.config['velocity_color'],
                ec=self.config['velocity_color'],
                alpha=0.6
            )

        # Draw trajectory
        if len(self.trajectory_history) > 1:
            traj = np.array(self.trajectory_history)
            ax.plot(
                traj[:, 0], traj[:, 1],
                color=self.config['trajectory_color'],
                linewidth=self.config['trajectory_linewidth'],
                alpha=0.7,
                label='Trajectory'
            )

    def draw_side_view(
        self,
        ax: plt.Axes,
        position: np.ndarray,
        attitude: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        **kwargs
    ) -> None:
        """
        Draw vehicle in side (XZ) view.

        Args:
            ax: Matplotlib 2D axis
            position: Vehicle position [x, y, z]
            attitude: Vehicle attitude [roll, pitch, yaw]
            velocity: Optional velocity vector
        """
        x, z = position[0], position[2]
        pitch = attitude[1]

        # Draw vehicle body
        self._draw_vehicle_body_side(ax, x, z, pitch)

        # Draw velocity vector
        if velocity is not None and self.config['show_velocity']:
            scale = self.config['velocity_scale']
            ax.arrow(
                x, z,
                velocity[0] * scale, velocity[2] * scale,
                head_width=0.5,
                head_length=0.3,
                fc=self.config['velocity_color'],
                ec=self.config['velocity_color'],
                alpha=0.6
            )

        # Draw trajectory
        if len(self.trajectory_history) > 1:
            traj = np.array(self.trajectory_history)
            ax.plot(
                traj[:, 0], traj[:, 2],
                color=self.config['trajectory_color'],
                linewidth=self.config['trajectory_linewidth'],
                alpha=0.7
            )

    def _draw_vehicle_body_2d(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        yaw: float
    ) -> None:
        """Draw simplified vehicle body in top-down view."""
        length = self.config['vehicle_length']
        width = self.config['vehicle_width']

        # Create arrow-shaped body
        # Points: nose, right-rear, center-rear, left-rear
        local_points = np.array([
            [length / 2, 0],           # Nose
            [-length / 2, width / 2],  # Right rear
            [-length / 3, 0],          # Center rear
            [-length / 2, -width / 2], # Left rear
        ])

        # Rotate by yaw
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
        rotated = local_points @ rotation.T

        # Translate to position
        translated = rotated + np.array([x, y])

        # Draw polygon
        vehicle = Polygon(
            translated,
            fill=True,
            facecolor=self.config['vehicle_color'],
            edgecolor='white',
            linewidth=2,
            alpha=0.9,
            zorder=10
        )
        ax.add_patch(vehicle)

    def _draw_vehicle_body_side(
        self,
        ax: plt.Axes,
        x: float,
        z: float,
        pitch: float
    ) -> None:
        """Draw simplified vehicle body in side view."""
        length = self.config['vehicle_length']
        height = self.config['vehicle_width'] * 0.6

        # Create ellipse-like body
        local_points = np.array([
            [length / 2, 0],            # Nose
            [length / 4, height / 2],   # Top front
            [-length / 4, height / 2],  # Top rear
            [-length / 2, 0],           # Tail
            [-length / 4, -height / 2], # Bottom rear
            [length / 4, -height / 2],  # Bottom front
        ])

        # Rotate by pitch
        cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
        rotation = np.array([[cos_pitch, -sin_pitch], [sin_pitch, cos_pitch]])
        rotated = local_points @ rotation.T

        # Translate (note: z is vertical in side view)
        translated = rotated + np.array([x, z])

        # Draw polygon
        vehicle = Polygon(
            translated,
            fill=True,
            facecolor=self.config['vehicle_color'],
            edgecolor='white',
            linewidth=2,
            alpha=0.9,
            zorder=10
        )
        ax.add_patch(vehicle)

    def get_trajectory(self) -> np.ndarray:
        """Get trajectory history as numpy array."""
        if not self.trajectory_history:
            return np.zeros((0, 3))
        return np.array(self.trajectory_history)

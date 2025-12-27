#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Static AUV Visualization Module (Matplotlib)

Provides static visualization for gym-ocean environments:
1. plot_initial_state() - Visualize environment after reset
2. plot_rollout_results() - Post-episode analysis figures

For real-time 3D rendering, use PyVistaRenderer.
"""

from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass, field
from collections import deque
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Model paths
MODELS_DIR = Path(__file__).parent.parent / 'resources' / 'models'


def load_obj(filepath: str) -> Tuple[np.ndarray, List]:
    """Load OBJ model file, return vertices and faces."""
    vertices = []
    faces = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.split()
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    parts = line.split()[1:]
                    face = [int(p.split('/')[0]) - 1 for p in parts]
                    faces.append(face)
    except:
        pass
    return np.array(vertices), faces


def transform_model(vertices: np.ndarray, position: np.ndarray, 
                   attitude: np.ndarray = None, scale: float = 1.0) -> np.ndarray:
    """Transform model vertices: scale, rotate, translate."""
    if len(vertices) == 0:
        return vertices
    
    # Validate and clean vertices
    v = np.asarray(vertices, dtype=np.float64)
    if np.any(np.isnan(v)) or np.any(np.isinf(v)):
        # Replace invalid values with zeros
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    
    v = v * scale
    
    if attitude is not None and len(attitude) >= 3:
        roll, pitch, yaw = attitude
        
        # Validate and clamp angles to reasonable ranges
        # Clamp to [-2π, 2π] to prevent overflow in cos/sin
        roll = np.clip(roll, -2*np.pi, 2*np.pi)
        pitch = np.clip(pitch, -2*np.pi, 2*np.pi)
        yaw = np.clip(yaw, -2*np.pi, 2*np.pi)
        
        # Replace NaN/Inf with 0
        roll = np.nan_to_num(roll, nan=0.0, posinf=0.0, neginf=0.0)
        pitch = np.nan_to_num(pitch, nan=0.0, posinf=0.0, neginf=0.0)
        yaw = np.nan_to_num(yaw, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Rotation matrices
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                       [np.sin(yaw), np.cos(yaw), 0],
                       [0, 0, 1]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                       [0, 1, 0],
                       [-np.sin(pitch), 0, np.cos(pitch)]])
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(roll), -np.sin(roll)],
                       [0, np.sin(roll), np.cos(roll)]])
        
        # Check for invalid values in rotation matrices
        if np.any(np.isnan(Rx)) or np.any(np.isnan(Ry)) or np.any(np.isnan(Rz)):
            # Skip rotation if matrices are invalid
            pass
        else:
            R = Rz @ Ry @ Rx
            # Check result before applying
            if not (np.any(np.isnan(R)) or np.any(np.isinf(R))):
                v = (R @ v.T).T
                # Clean up any invalid results
                v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Validate position
    position = np.asarray(position, dtype=np.float64)
    position = np.nan_to_num(position, nan=0.0, posinf=0.0, neginf=0.0)
    
    v += position
    return v


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    colors: Dict[str, str] = field(default_factory=lambda: {
        'path': '#16a34a',
        'trajectory': '#dc2626',
        'obstacle': '#7c3aed',
        'terrain': '#6b7280',
        'current': '#0891b2',
        'vehicle': '#f59e0b',
        'start': '#22c55e',
        'goal': '#ef4444',
        'water_surface': '#60a5fa',
        'target': '#FF6600',
        'dock': '#8B0000',
        'sensor_target': '#FFD700',
        'sensor_normal': '#00CED1',
    })
    figsize: Tuple[int, int] = (14, 10)
    history_length: int = 10000  # 增加默认值以支持更长的 episode


# =============================================================================
# Data History
# =============================================================================

class DataHistory:
    """Container for episode data history."""

    def __init__(self, maxlen: int = 10000):
        self.maxlen = maxlen
        self.reset()

    def reset(self):
        self.time = deque(maxlen=self.maxlen)
        self.position = deque(maxlen=self.maxlen)
        self.velocity = deque(maxlen=self.maxlen)
        self.attitude = deque(maxlen=self.maxlen)
        self.action = deque(maxlen=self.maxlen)
        self.actuators = deque(maxlen=self.maxlen)
        self.errors = deque(maxlen=self.maxlen)
        self.cumulative_reward = deque(maxlen=self.maxlen)
        self.reference_path = None
        self.path_waypoints = None
        self.task_name = None
        self._hover_target = None

    def update(self, env, action: np.ndarray):
        """Update history with current state."""
        step_size = env.config.get('step_size', 0.1) if hasattr(env, 'config') else 0.1
        self.time.append(len(self.time) * step_size)

        # 记录任务类型
        task_name = getattr(env, 'task_name', '')
        if self.task_name is None:
            self.task_name = task_name
        if task_name not in ('hover', 'docking') and self.reference_path is None:
            if hasattr(env, 'path') and env.path is not None:
                self.reference_path = env.path
                if hasattr(env.path, 'waypoints'):
                    self.path_waypoints = np.asarray(env.path.waypoints).copy()
        
        # 记录 hover 目标位置
        if task_name == 'hover' and hasattr(env, '_target_position'):
            self._hover_target = env._target_position

        if hasattr(env, 'vehicle') and env.vehicle is not None:
            self.position.append(env.vehicle.position.copy())
            self.velocity.append(env.vehicle.velocity.copy())
            self.attitude.append(env.vehicle.attitude.copy())
            if hasattr(env.vehicle, 'actuators'):
                act = env.vehicle.actuators
                if hasattr(act, 'n'):
                    self.actuators.append([act.n, act.delta_r, act.delta_s])
                elif hasattr(act, 'thrust'):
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

        self.action.append(action.copy() if action is not None else np.zeros(3))

        # 收集误差信息（根据任务类型）
        task_name = getattr(env, 'task_name', '')
        if task_name == 'hover':
            # Hover 任务：收集位置误差
            target_pos = getattr(env, '_target_position', None)
            if target_pos is not None and hasattr(env, 'vehicle'):
                pos_error = np.linalg.norm(env.vehicle.position - target_pos)
                # [position_error, velocity_magnitude, attitude_error]
                vel_mag = np.linalg.norm(env.vehicle.velocity)
                att_error = np.sqrt(env.vehicle.attitude[0]**2 + env.vehicle.attitude[1]**2)
                self.errors.append([pos_error, vel_mag, att_error])
            else:
                self.errors.append([0, 0, 0])
        elif hasattr(env, 'path_follower') and env.path_follower is not None:
            # 路径跟踪任务：收集跟踪误差
            self.errors.append([
                getattr(env.path_follower, 'cross_track_error', 0.0),
                getattr(env.path_follower, 'heading_error', 0.0),
                getattr(env.path_follower, 'pitch_error', 0.0),
            ])
        else:
            self.errors.append([0, 0, 0])

        self.cumulative_reward.append(getattr(env, '_episode_return', 0))

    def to_arrays(self) -> Dict[str, Any]:
        return {
            'time': np.array(self.time),
            'position': np.array(self.position),
            'velocity': np.array(self.velocity),
            'attitude': np.array(self.attitude),
            'action': np.array(self.action),
            'actuators': np.array(self.actuators),
            'errors': np.array(self.errors),
            'cumulative_reward': np.array(self.cumulative_reward),
            'task_name': self.task_name,
            'hover_target': self._hover_target,
        }

    def __len__(self):
        return len(self.time)


# =============================================================================
# Main Visualizer
# =============================================================================

class AUVVisualizer:
    """
    Static AUV visualization system.
    
    Usage:
        viz = AUVVisualizer()
        
        # After env.reset()
        viz.plot_initial_state(env, save_path='initial.png')
        
        # During episode
        for step in range(max_steps):
            obs, reward, done, _, info = env.step(action)
            viz.update(env, action)
            if done: break
        
        # After episode
        viz.plot_rollout_results(save_dir='./results')
    """

    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()
        self.history = DataHistory(maxlen=self.config.history_length)

    # =========================================================================
    # 1. Initial State Visualization
    # =========================================================================

    def plot_initial_state(
        self,
        env,
        save_path: Optional[str] = None,
        figsize: Optional[Tuple[int, int]] = None
    ) -> plt.Figure:
        """Visualize environment after reset."""
        figsize = figsize or self.config.figsize
        fig = plt.figure(figsize=figsize)

        ax_3d = fig.add_subplot(2, 2, 1, projection='3d')
        ax_top = fig.add_subplot(2, 2, 2)
        ax_side = fig.add_subplot(2, 2, 3)
        ax_info = fig.add_subplot(2, 2, 4)

        self._draw_3d_view(ax_3d, env)
        self._draw_top_view(ax_top, env)
        self._draw_side_view(ax_side, env)
        self._draw_info_panel(ax_info, env)

        fig.suptitle('Environment Initial State', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {save_path}")

        return fig

    def _draw_3d_view(self, ax, env):
        """Draw 3D environment view with terrain, current, obstacles."""
        colors = self.config.colors
        bounds = self._get_bounds(env)

        # 1. Terrain (seafloor)
        if hasattr(env, 'terrain') and env.terrain is not None:
            self._draw_terrain_3d(ax, env.terrain, bounds)
        else:
            # Simple ocean cube if no terrain
            self._draw_ocean_cube(ax, bounds)

        # 2. Water surface
        self._draw_water_surface(ax, bounds)

        # 3. Obstacles (different colors for different movement patterns)
        if hasattr(env, 'obstacles') and env.obstacles:
            pattern_colors = {
                'random_walk': '#22c55e',      # 绿色 - 鱼群
                'current_drift': '#0ea5e9',    # 蓝色 - 漂浮物
                'linear': '#f97316',           # 橙色 - 船只
                'waypoint_path': '#f97316',    # 橙色 - 船只
                'oscillating': '#eab308',      # 黄色 - 浮标
                'static': '#7c3aed',           # 紫色 - 静态
            }
            pattern_markers = {
                'random_walk': 'o',
                'current_drift': 's',
                'linear': '^',
                'waypoint_path': '^',
                'oscillating': 'd',
                'static': 'x',
            }
            for i, obs in enumerate(env.obstacles):
                pattern = getattr(obs, 'movement_pattern', None)
                pattern_name = pattern.value if pattern else 'static'
                color = pattern_colors.get(pattern_name, colors['obstacle'])
                marker = pattern_markers.get(pattern_name, 'x')
                self._draw_obstacle_3d(ax, obs.position, obs.radius, color)
                label = pattern_name if i == 0 else None
                ax.scatter(*obs.position, c=color, s=100, marker=marker, 
                          zorder=20, edgecolors='white', linewidths=1, label=label)

        # 4. Path
        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_3d(ax, env.path, colors['path'])

        # 5. Task elements (target, dock, sensors, trajectory)
        self._draw_task_elements_3d(ax, env)

        # 6. Vehicle (with 3D model)
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            self._draw_auv_model(ax, env.vehicle, colors['vehicle'])

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')
        ax.set_xlim(bounds['x'])
        ax.set_ylim(bounds['y'])
        ax.set_zlim(bounds['z'])
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title('3D View')

    def _draw_top_view(self, ax, env):
        """Draw top-down (XY) view with terrain contours and current field."""
        colors = self.config.colors
        bounds = self._get_bounds(env)

        # 1. Terrain depth contours
        if hasattr(env, 'terrain') and env.terrain is not None:
            self._draw_terrain_contours(ax, env.terrain, bounds)

        # 2. Current field
        if hasattr(env, 'current') and env.current is not None:
            self._draw_current_field(ax, env.current, bounds)

        # 3. Path
        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_2d(ax, env.path, colors['path'], 'xy')

        # 4. Obstacles
        if hasattr(env, 'obstacles') and env.obstacles:
            for obs in env.obstacles:
                circle = Circle((obs.position[0], obs.position[1]), obs.radius,
                               color=colors['obstacle'], alpha=0.6, label='Obstacle')
                ax.add_patch(circle)

        # 5. Task elements
        self._draw_task_elements_2d(ax, env, 'xy')

        # 6. Vehicle
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            yaw = env.vehicle.attitude[2]
            ax.scatter(pos[0], pos[1], c=colors['vehicle'], s=100, marker='o',
                      edgecolors='white', linewidths=2, zorder=10)
            ax.arrow(pos[0], pos[1], 5*np.cos(yaw), 5*np.sin(yaw),
                    head_width=2, head_length=1, fc=colors['vehicle'], ec=colors['vehicle'])

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_title('Top View (XY) + Current')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    def _draw_side_view(self, ax, env):
        """Draw side (XZ) view."""
        colors = self.config.colors
        bounds = self._get_bounds(env)

        ax.axhline(y=0, color=colors['water_surface'], linewidth=3, alpha=0.9, label='Surface')
        ax.fill_between([bounds['x'][0], bounds['x'][1]], 0, 2, color=colors['water_surface'], alpha=0.3)

        if hasattr(env, 'path') and env.path is not None:
            self._draw_path_2d(ax, env.path, colors['path'], 'xz')

        self._draw_task_elements_2d(ax, env, 'xz')

        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            ax.scatter(pos[0], pos[2], c=colors['vehicle'], s=100, marker='o',
                      edgecolors='white', linewidths=2, zorder=10, label='AUV')

        ax.axhline(y=bounds['z'][0], color='#8B7355', linewidth=2, alpha=0.8, label='Seafloor')
        ax.fill_between([bounds['x'][0], bounds['x'][1]], bounds['z'][0], bounds['z'][0]-5, color='#8B7355', alpha=0.5)

        ax.set_xlim(bounds['x'])
        ax.set_ylim([bounds['z'][0]-5, 5])
        ax.set_xlabel('North [m]')
        ax.set_ylabel('Depth [m]')
        ax.set_title('Side View (XZ)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)

    def _draw_info_panel(self, ax, env):
        """Draw info panel."""
        ax.axis('off')
        lines = ["Environment Configuration", "=" * 30]

        if hasattr(env, 'task_name'):
            lines.append(f"Task: {env.task_name}")
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            pos = env.vehicle.position
            lines.append(f"Position: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}]")
        if hasattr(env, 'path') and env.path is not None:
            if hasattr(env.path, 'length'):
                lines.append(f"Path Length: {env.path.length:.1f} m")
            if hasattr(env.path, 'waypoints'):
                lines.append(f"Waypoints: {len(env.path.waypoints)}")
        if hasattr(env, 'obstacles'):
            lines.append(f"Obstacles: {len(env.obstacles)}")
        if hasattr(env, 'terrain') and env.terrain is not None:
            lines.append("Terrain: Enabled")

        ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
               fontsize=10, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_title('Info')

    # =========================================================================
    # 2. Rollout Results
    # =========================================================================

    def plot_rollout_results(
        self,
        save_dir: Optional[str] = None,
        show: bool = True,
        termination_reason: str = None,
        termination_details: Dict = None,
        is_success: bool = None,
    ) -> Dict[str, plt.Figure]:
        """Plot comprehensive rollout results.
        
        Args:
            save_dir: Directory to save figures
            show: Whether to display figures
            termination_reason: Reason for episode termination
            termination_details: Additional termination details
            is_success: Whether the episode was successful
        """
        if len(self.history) < 2:
            print("Warning: Not enough data")
            return {}

        data = self.history.to_arrays()
        figures = {}

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        # Trajectory 3D
        fig = self._plot_trajectory_3d(data)
        figures['trajectory'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'trajectory_3d.png'), dpi=150)

        # State history
        fig = self._plot_state_history(data)
        figures['state'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'state_history.png'), dpi=150)

        # Control history
        fig = self._plot_control_history(data)
        figures['control'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'control_history.png'), dpi=150)

        # Error history
        fig = self._plot_error_history(data)
        figures['error'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'error_history.png'), dpi=150)

        # Summary (with termination info)
        fig = self._plot_summary(
            data, 
            termination_reason=termination_reason,
            termination_details=termination_details,
            is_success=is_success,
        )
        figures['summary'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'summary.png'), dpi=150)

        if save_dir:
            print(f"Saved {len(figures)} figures to: {save_dir}")

        if show:
            plt.show()

        return figures

    def _plot_trajectory_3d(self, data: Dict) -> plt.Figure:
        """Plot 3D trajectory comparison."""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        colors = self.config.colors
        positions = data['position']
        task_name = data.get('task_name', '')
        hover_target = data.get('hover_target')

        # Bounds
        bounds = self._get_bounds_from_data(data)
        self._draw_ocean_cube(ax, bounds)

        if task_name == 'hover':
            # Hover 任务：显示目标点
            if hover_target is not None:
                ax.scatter(*hover_target, c=colors['target'], s=200, marker='*', 
                          edgecolors='white', linewidths=2, label='Target', zorder=10)
                # 绘制目标区域球体（容差范围）
                tolerance = 1.0  # 默认容差
                u, v = np.linspace(0, 2*np.pi, 20), np.linspace(0, np.pi, 10)
                x = hover_target[0] + tolerance * np.outer(np.cos(u), np.sin(v))
                y = hover_target[1] + tolerance * np.outer(np.sin(u), np.sin(v))
                z = hover_target[2] + tolerance * np.outer(np.ones_like(u), np.cos(v))
                ax.plot_wireframe(x, y, z, color=colors['target'], alpha=0.2, linewidth=0.5)
        else:
            # 路径跟踪任务：显示参考路径
            if self.history.reference_path is not None:
                path = self.history.reference_path
                if hasattr(path, 'length') and hasattr(path, '__call__'):
                    try:
                        u = np.linspace(0, path.length, 200)
                        pts = np.array([path(u_) for u_ in u])
                        ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], color=colors['path'],
                                 linestyle='--', linewidth=2.5, alpha=0.8, label='Reference')
                    except:
                        pass
                if self.history.path_waypoints is not None:
                    wps = self.history.path_waypoints
                    ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], color=colors['path'],
                                s=80, marker='^', edgecolors='white', linewidths=1.5, label='Waypoints')

        # Actual trajectory
        ax.plot3D(positions[:, 0], positions[:, 1], positions[:, 2],
                 color=colors['trajectory'], linewidth=2, label='Actual')

        # Start/end
        ax.scatter(*positions[0], c=colors['start'], s=150, marker='o', edgecolors='white', linewidths=2, label='Start')
        ax.scatter(*positions[-1], c=colors['goal'], s=150, marker='x', linewidths=3, label='End')

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')
        ax.set_xlim(bounds['x'])
        ax.set_ylim(bounds['y'])
        ax.set_zlim(bounds['z'])
        ax.legend()
        title = 'Hover Position' if task_name == 'hover' else 'Trajectory Comparison'
        ax.set_title(title)
        plt.tight_layout()
        return fig

    def _plot_state_history(self, data: Dict) -> plt.Figure:
        """Plot state history."""
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        t = data['time']

        axes[0].plot(t, data['position'][:, 0], 'r-', label='N')
        axes[0].plot(t, data['position'][:, 1], 'g-', label='E')
        axes[0].plot(t, data['position'][:, 2], 'b-', label='D')
        axes[0].set_ylabel('Position [m]')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, data['velocity'][:, 0], 'r-', label='u')
        axes[1].plot(t, data['velocity'][:, 1], 'g-', label='v')
        axes[1].plot(t, data['velocity'][:, 2], 'b-', label='w')
        axes[1].set_ylabel('Velocity [m/s]')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(t, np.rad2deg(data['attitude'][:, 0]), 'r-', label='Roll')
        axes[2].plot(t, np.rad2deg(data['attitude'][:, 1]), 'g-', label='Pitch')
        axes[2].plot(t, np.rad2deg(data['attitude'][:, 2]), 'b-', label='Yaw')
        axes[2].set_ylabel('Attitude [deg]')
        axes[2].set_xlabel('Time [s]')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        fig.suptitle('State History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def _plot_control_history(self, data: Dict) -> plt.Figure:
        """Plot control history."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        t = data['time']

        actions = data['action']
        if actions.shape[1] >= 3:
            axes[0].plot(t, actions[:, 0], 'r-', label='a[0]')
            axes[0].plot(t, actions[:, 1], 'g-', label='a[1]')
            axes[0].plot(t, actions[:, 2], 'b-', label='a[2]')
        elif actions.shape[1] == 2:
            axes[0].plot(t, actions[:, 0], 'g-', label='a[0]')
            axes[0].plot(t, actions[:, 1], 'b-', label='a[1]')
        axes[0].set_ylabel('Action [-1, 1]')
        axes[0].set_ylim([-1.2, 1.2])
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('RL Actions')

        act = data['actuators']
        axes[1].plot(t, act[:, 0], 'r-', label='Thrust')
        axes[1].plot(t, np.rad2deg(act[:, 1]), 'g-', label='Rudder [deg]')
        axes[1].plot(t, np.rad2deg(act[:, 2]), 'b-', label='Elevator [deg]')
        axes[1].set_ylabel('Actuator')
        axes[1].set_xlabel('Time [s]')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Actuators')

        fig.suptitle('Control History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    def _plot_error_history(self, data: Dict) -> plt.Figure:
        """Plot error history."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        t = data['time']
        err = data['errors']
        task_name = data.get('task_name', '')
        
        if task_name == 'hover':
            # Hover 任务：显示位置误差、速度、姿态误差
            axes[0].plot(t, err[:, 0], 'r-', linewidth=1.5)
            axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[0].fill_between(t, 0, err[:, 0], alpha=0.3, color='r')
            axes[0].set_ylabel('Position Error [m]')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(t, err[:, 1], 'b-', linewidth=1.5, label='Speed [m/s]')
            axes[1].plot(t, np.rad2deg(err[:, 2]), 'g-', linewidth=1.5, label='Attitude Error [deg]')
            axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[1].set_ylabel('Value')
            axes[1].set_xlabel('Time [s]')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            fig.suptitle('Hover Errors', fontsize=14, fontweight='bold')
        else:
            # 路径跟踪任务：显示 cross-track、heading、pitch 误差
            axes[0].plot(t, err[:, 0], 'r-', linewidth=1.5)
            axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[0].fill_between(t, 0, err[:, 0], alpha=0.3, color='r')
            axes[0].set_ylabel('Cross-track [m]')
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(t, np.rad2deg(err[:, 1]), 'b-', linewidth=1.5, label='Heading')
            axes[1].plot(t, np.rad2deg(err[:, 2]), 'g-', linewidth=1.5, label='Pitch')
            axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[1].set_ylabel('Error [deg]')
            axes[1].set_xlabel('Time [s]')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            fig.suptitle('Tracking Errors', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig

    def _plot_summary(
        self, 
        data: Dict,
        termination_reason: str = None,
        termination_details: Dict = None,
        is_success: bool = None,
    ) -> plt.Figure:
        """Plot summary with termination information."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        t = data['time']

        # Reward
        axes[0, 0].plot(t, data['cumulative_reward'], 'g-', linewidth=2)
        axes[0, 0].fill_between(t, 0, data['cumulative_reward'], alpha=0.3, color='g')
        axes[0, 0].set_ylabel('Cumulative Reward')
        axes[0, 0].set_xlabel('Time [s]')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_title('Reward')

        # Speed
        speed = np.linalg.norm(data['velocity'], axis=1)
        axes[0, 1].plot(t, speed, 'b-', linewidth=1.5)
        axes[0, 1].axhline(y=np.mean(speed), color='r', linestyle='--', label=f'Mean: {np.mean(speed):.2f}')
        axes[0, 1].set_ylabel('Speed [m/s]')
        axes[0, 1].set_xlabel('Time [s]')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_title('Speed')

        # Error distribution
        err_data = [np.abs(data['errors'][:, 0]), np.abs(np.rad2deg(data['errors'][:, 1]))]
        axes[1, 0].boxplot(err_data, labels=['Cross-track [m]', 'Heading [deg]'])
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].set_title('Error Distribution')

        # Summary text with termination info
        axes[1, 1].axis('off')
        total_time = t[-1] - t[0]
        total_dist = np.sum(np.linalg.norm(np.diff(data['position'], axis=0), axis=1))
        
        # 确定结果状态和颜色
        if is_success is not None:
            status = "SUCCESS" if is_success else "FAILED"
            status_color = '#28a745' if is_success else '#dc3545'
        else:
            status = "UNKNOWN"
            status_color = '#6c757d'
        
        # 格式化终止原因
        reason_str = termination_reason or "unknown"
        reason_display = reason_str.replace('_', ' ').upper()
        
        # 格式化终止详情
        details_str = ""
        if termination_details:
            detail_items = []
            for k, v in termination_details.items():
                if isinstance(v, float):
                    detail_items.append(f"  {k}: {v:.2f}")
                else:
                    detail_items.append(f"  {k}: {v}")
            if detail_items:
                details_str = "\n" + "\n".join(detail_items[:4])  # 最多显示4项
        
        summary = (
            f"Duration:      {total_time:.1f} s\n"
            f"Steps:         {len(t)}\n"
            f"Distance:      {total_dist:.1f} m\n"
            f"Mean Speed:    {total_dist/total_time:.2f} m/s\n"
            f"Final Reward:  {data['cumulative_reward'][-1]:.2f}\n"
            f"Mean CT Error: {np.mean(np.abs(data['errors'][:, 0])):.3f} m\n"
            f"Max CT Error:  {np.max(np.abs(data['errors'][:, 0])):.3f} m"
        )
        
        # 绘制状态标签
        axes[1, 1].text(0.5, 0.98, status, transform=axes[1, 1].transAxes,
                       fontsize=16, fontweight='bold', ha='center', va='top',
                       color='white',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=status_color, edgecolor='none'))
        
        # 绘制终止原因
        axes[1, 1].text(0.5, 0.85, f"Reason: {reason_display}", transform=axes[1, 1].transAxes,
                       fontsize=11, ha='center', va='top', color='#333333')
        
        # 绘制统计摘要
        axes[1, 1].text(0.1, 0.72, summary, transform=axes[1, 1].transAxes,
                       fontsize=11, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.8))
        
        # 绘制终止详情（如果有）
        if details_str:
            axes[1, 1].text(0.1, 0.15, f"Details:{details_str}", transform=axes[1, 1].transAxes,
                           fontsize=9, verticalalignment='top', fontfamily='monospace',
                           color='#666666')
        
        axes[1, 1].set_title('Summary')

        fig.suptitle('Performance Summary', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig

    # =========================================================================
    # Task-Specific Elements
    # =========================================================================

    def _draw_task_elements_3d(self, ax, env):
        """Draw task-specific elements in 3D."""
        # Hover target
        if hasattr(env, '_target_position') and env._target_position is not None:
            target = env._target_position
            tolerance = getattr(env, '_position_tolerance', 1.0)
            ax.scatter(*target, c='#FF6600', s=200, marker='*', edgecolors='white', label='Target', zorder=15)
            u, v = np.linspace(0, 2*np.pi, 20), np.linspace(0, np.pi, 10)
            x = target[0] + tolerance * np.outer(np.cos(u), np.sin(v))
            y = target[1] + tolerance * np.outer(np.sin(u), np.sin(v))
            z = target[2] + tolerance * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_wireframe(x, y, z, color='#FFAA00', alpha=0.3, linewidth=0.5)

        # Docking station (with 3D model)
        if hasattr(env, '_docking_position') and env._docking_position is not None:
            dock = env._docking_position
            station = getattr(env, 'docking_station', {})
            approach = np.array(station.get('approach_direction', [1, 0, 0]))
            self._draw_docking_station_model(ax, dock, approach, station)
            # Approach corridor
            end = dock + approach * 15
            ax.plot([dock[0], end[0]], [dock[1], end[1]], [dock[2], end[2]], 
                   'g--', linewidth=2, alpha=0.7, label='Approach')

        # Sensor nodes
        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if nodes:
            target_idx = getattr(env, '_target_node_idx', -1)
            terrain = getattr(env, 'terrain', None)
            for i, node in enumerate(nodes):
                pos = node.position if hasattr(node, 'position') else None
                if pos is not None:
                    is_target = (i == target_idx)
                    color = '#FFD700' if is_target else '#00CED1'
                    z = terrain.get_seafloor_z(pos[0], pos[1]) + 1.0 if terrain else pos[2]
                    ax.scatter(pos[0], pos[1], z, c=color, s=150 if is_target else 80,
                              marker='*' if is_target else 'o', edgecolors='white', zorder=12)

        # Trajectory
        traj = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if traj is not None:
            pts = None
            if hasattr(traj, 'positions') and len(traj.positions) > 1:
                pts = np.array(traj.positions)
            elif hasattr(traj, 'get_position'):
                dur = getattr(traj, 'duration', 100.0)
                pts = np.array([traj.get_position(t) for t in np.linspace(0, dur, 100)])
            if pts is not None and len(pts) > 1:
                ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], color='#9932CC', linestyle='--', linewidth=2, label='Ref Traj')
                ax.scatter(*pts[0], c='#00FF00', s=100, marker='o', zorder=15)
                ax.scatter(*pts[-1], c='#FF0000', s=100, marker='x', zorder=15)

    def _draw_task_elements_2d(self, ax, env, view: str = 'xy'):
        """Draw task-specific elements in 2D."""
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)

        if hasattr(env, '_target_position') and env._target_position is not None:
            t = env._target_position
            tol = getattr(env, '_position_tolerance', 1.0)
            ax.scatter(t[i1], t[i2], c='#FF6600', s=200, marker='*', edgecolors='white', zorder=15)
            ax.add_patch(Circle((t[i1], t[i2]), tol, fill=False, color='#FFAA00', linestyle='--', linewidth=2))

        if hasattr(env, '_docking_position') and env._docking_position is not None:
            d = env._docking_position
            ax.scatter(d[i1], d[i2], c='#8B0000', s=300, marker='s', edgecolors='white', zorder=15)

        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if nodes:
            target_idx = getattr(env, '_target_node_idx', -1)
            for i, node in enumerate(nodes):
                pos = node.position if hasattr(node, 'position') else None
                if pos is not None:
                    is_target = (i == target_idx)
                    ax.scatter(pos[i1], pos[i2], c='#FFD700' if is_target else '#00CED1',
                              s=120 if is_target else 60, edgecolors='white', zorder=12)

    # =========================================================================
    # Drawing Helpers
    # =========================================================================

    def _get_bounds(self, env) -> Dict:
        """Get bounds from environment using unified BoundsConfig."""
        # 优先使用环境的 bounds 属性（BoundsConfig）
        if hasattr(env, 'bounds') and env.bounds is not None:
            return {
                'x': env.bounds.x_bounds,
                'y': env.bounds.y_bounds,
                'z': env.bounds.z_bounds,
            }

        # 次优先：从地形获取
        if hasattr(env, 'terrain') and env.terrain is not None:
            terrain = env.terrain
            return {
                'x': (terrain.x_min, terrain.x_max),
                'y': (terrain.y_min, terrain.y_max),
                'z': (terrain.terrain_data.min(), 10),
            }

        # 后备：从路径计算
        if hasattr(env, 'path') and env.path is not None and hasattr(env.path, 'waypoints'):
            wps = np.asarray(env.path.waypoints)
            margin = 20
            return {
                'x': (wps[:, 0].min() - margin, wps[:, 0].max() + margin),
                'y': (wps[:, 1].min() - margin, wps[:, 1].max() + margin),
                'z': (wps[:, 2].min() - 10, 10),
            }

        # 默认值
        return {'x': (-100, 100), 'y': (-100, 100), 'z': (-50, 10)}

    def _get_bounds_from_data(self, data: Dict) -> Dict:
        """Get bounds from trajectory data."""
        pos = data['position']
        margin = 20
        bounds = {
            'x': (pos[:, 0].min() - margin, pos[:, 0].max() + margin),
            'y': (pos[:, 1].min() - margin, pos[:, 1].max() + margin),
            'z': (pos[:, 2].min() - 10, 10),
        }
        if self.history.path_waypoints is not None:
            wps = self.history.path_waypoints
            bounds['x'] = (min(bounds['x'][0], wps[:, 0].min() - margin), max(bounds['x'][1], wps[:, 0].max() + margin))
            bounds['y'] = (min(bounds['y'][0], wps[:, 1].min() - margin), max(bounds['y'][1], wps[:, 1].max() + margin))
            bounds['z'] = (min(bounds['z'][0], wps[:, 2].min() - 10), 10)
        return bounds

    def _draw_ocean_cube(self, ax, bounds: Dict):
        """Draw ocean volume cube."""
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        x0, x1 = bounds['x']
        y0, y1 = bounds['y']
        z_floor = bounds['z'][0]

        # Surface
        x, y = np.linspace(x0, x1, 10), np.linspace(y0, y1, 10)
        X, Y = np.meshgrid(x, y)
        ax.plot_surface(X, Y, np.zeros_like(X), color='#60a5fa', alpha=0.5, linewidth=0)

        # Cube faces
        faces = [
            [(x0, y0, z_floor), (x1, y0, z_floor), (x1, y1, z_floor), (x0, y1, z_floor)],
            [(x0, y0, 0), (x1, y0, 0), (x1, y0, z_floor), (x0, y0, z_floor)],
            [(x0, y1, 0), (x1, y1, 0), (x1, y1, z_floor), (x0, y1, z_floor)],
            [(x0, y0, 0), (x0, y1, 0), (x0, y1, z_floor), (x0, y0, z_floor)],
            [(x1, y0, 0), (x1, y1, 0), (x1, y1, z_floor), (x1, y0, z_floor)],
        ]
        for face in faces:
            ax.add_collection3d(Poly3DCollection([face], alpha=0.15, facecolor='#60a5fa', edgecolor='#3b82f6', linewidth=1))

    def _draw_sphere(self, ax, center, radius, color):
        """Draw sphere."""
        u, v = np.linspace(0, 2*np.pi, 15), np.linspace(0, np.pi, 10)
        x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color=color, alpha=0.4)

    def _draw_path_3d(self, ax, path, color, n=200):
        """Draw path in 3D."""
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, n)
                pts = np.array([path(u_) for u_ in u])
                ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linestyle='--', linewidth=2, alpha=0.7, label='Path')
            except:
                pass
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], color=color, s=50, marker='^', alpha=0.8, edgecolors='white')

    def _draw_path_2d(self, ax, path, color, view='xy', n=200):
        """Draw path in 2D."""
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, n)
                pts = np.array([path(u_) for u_ in u])
                ax.plot(pts[:, i1], pts[:, i2], color=color, linestyle='--', linewidth=2, alpha=0.7, label='Path')
            except:
                pass
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            ax.scatter(wps[:, i1], wps[:, i2], color=color, s=50, marker='^', alpha=0.8)

    def _draw_auv_model(self, ax, vehicle, color: str):
        """Draw AUV using 3D OBJ model or fallback to simple shape."""
        pos = vehicle.position
        attitude = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
        
        # Try loading OBJ model
        model_path = MODELS_DIR / 'auv.obj'
        if model_path.exists():
            vertices, faces = load_obj(str(model_path))
            if len(vertices) > 0 and len(faces) > 0:
                # Transform: scale to ~4m length (original is 4m, scale=1), rotate, translate
                v = transform_model(vertices, pos, attitude, scale=1.5)
                
                # Draw faces with bright color for visibility
                polys = [[v[idx] for idx in face] for face in faces if len(face) >= 3]
                pc = Poly3DCollection(polys, alpha=1.0, facecolor='#FF8C00',  # Bright orange
                                     edgecolor='black', linewidth=0.8, zorder=100)
                ax.add_collection3d(pc)
                # Add marker and label
                ax.scatter(*pos, c='white', s=50, marker='o', zorder=101, edgecolors='black')
                ax.text(pos[0]+1, pos[1]+1, pos[2]+3, 'AUV', fontsize=9, fontweight='bold', 
                       color='darkorange', zorder=102)
                return
        
        # Fallback: simple torpedo shape
        self._draw_torpedo_shape(ax, pos, attitude, color)

    def _draw_torpedo_shape(self, ax, pos, attitude, color):
        """Draw simple torpedo shape as fallback."""
        yaw = attitude[2] if len(attitude) > 2 else 0
        length, radius = 2.0, 0.3
        
        # Body cylinder
        theta = np.linspace(0, 2*np.pi, 12)
        x_cyl = np.linspace(-length/2, length/2, 10)
        Theta, X = np.meshgrid(theta, x_cyl)
        Y = radius * np.cos(Theta)
        Z = radius * np.sin(Theta)
        
        # Rotate by yaw
        X_rot = X * np.cos(yaw) - Y * np.sin(yaw) + pos[0]
        Y_rot = X * np.sin(yaw) + Y * np.cos(yaw) + pos[1]
        Z_rot = Z + pos[2]
        
        ax.plot_surface(X_rot, Y_rot, Z_rot, color=color, alpha=0.8, linewidth=0)
        ax.scatter(*pos, c=color, s=80, marker='o', edgecolors='white', linewidths=1, zorder=20, label='AUV')

    def _draw_obstacle_3d(self, ax, position, radius, color):
        """Draw obstacle as visible sphere with wireframe."""
        u = np.linspace(0, 2*np.pi, 20)
        v = np.linspace(0, np.pi, 15)
        x = position[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = position[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = position[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        
        # Solid surface
        ax.plot_surface(x, y, z, color=color, alpha=0.6, linewidth=0, zorder=5)
        # Wireframe for visibility
        ax.plot_wireframe(x, y, z, color='darkred', alpha=0.4, linewidth=0.5, zorder=6)

    def _draw_docking_station_model(self, ax, position, approach_dir, station_config):
        """Draw docking station using 3D model or fallback."""
        radius = station_config.get('radius', 3.0)
        height = station_config.get('height', 4.0)
        
        # Calculate orientation from approach direction
        yaw = np.arctan2(approach_dir[1], approach_dir[0])
        attitude = np.array([0, 0, yaw])
        
        # Try loading OBJ model
        model_path = MODELS_DIR / 'docking_station.obj'
        if model_path.exists():
            vertices, faces = load_obj(str(model_path))
            if len(vertices) > 0 and len(faces) > 0:
                # Transform with larger scale for visibility
                v = transform_model(vertices, position, attitude, scale=1.5)
                
                # Draw faces with better visibility
                polys = [[v[idx] for idx in face if idx < len(v)] for face in faces if len(face) >= 3]
                polys = [p for p in polys if len(p) >= 3]
                if polys:
                    pc = Poly3DCollection(polys, alpha=1.0, facecolor='#DC143C',  # Crimson red
                                         edgecolor='black', linewidth=0.8, zorder=90)
                    ax.add_collection3d(pc)
                    # Add bright yellow beacons on top
                    for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
                        bx = position[0] + 5 * np.cos(angle + yaw)
                        by = position[1] + 5 * np.sin(angle + yaw)
                        bz = position[2] + 4
                        ax.scatter(bx, by, bz, c='#FFD700', s=120, marker='o', zorder=95, edgecolors='black')
                    ax.scatter(*position, c='#FFD700', s=200, marker='*', zorder=96, edgecolors='black', label='Dock')
                    ax.text(position[0]+2, position[1]+2, position[2]+6, 'DOCK', fontsize=10, fontweight='bold', 
                           ha='center', color='darkred', zorder=97)
                    return
        
        # Fallback: cylinder + cone
        self._draw_docking_cylinder(ax, position, approach_dir, radius, height)

    def _draw_docking_cylinder(self, ax, position, approach_dir, radius, height):
        """Draw simple docking station shape."""
        # Main cylinder
        theta = np.linspace(0, 2*np.pi, 20)
        z_cyl = np.linspace(-height/2, height/2, 10)
        Theta, Z = np.meshgrid(theta, z_cyl)
        X = radius * np.cos(Theta) + position[0]
        Y = radius * np.sin(Theta) + position[1]
        Z = Z + position[2]
        
        ax.plot_surface(X, Y, Z, color='#8B0000', alpha=0.6, linewidth=0)
        
        # Docking port (cone)
        cone_length = radius * 2
        end_pos = position + approach_dir * cone_length
        ax.plot([position[0], end_pos[0]], [position[1], end_pos[1]], 
               [position[2], end_pos[2]], 'y-', linewidth=4, zorder=20)
        
        # Beacons
        for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
            bx = position[0] + (radius+0.5) * np.cos(angle)
            by = position[1] + (radius+0.5) * np.sin(angle)
            bz = position[2] + height/2 + 0.5
            ax.scatter(bx, by, bz, c='yellow', s=60, marker='o', zorder=25)
        
        ax.scatter(*position, c='yellow', s=100, marker='*', zorder=25, label='Dock')

    def _draw_terrain_3d(self, ax, terrain, bounds: Dict):
        """Draw 3D terrain surface with depth-based coloring."""
        try:
            # Subsample for performance
            step = max(1, terrain.terrain_data.shape[0] // 50)
            x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
            y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
            Z = terrain.terrain_data[::step, ::step]
            X, Y = np.meshgrid(x, y)
            
            # Clip to bounds
            mask_x = (X >= bounds['x'][0]) & (X <= bounds['x'][1])
            mask_y = (Y >= bounds['y'][0]) & (Y <= bounds['y'][1])
            mask = mask_x & mask_y
            
            # Create seafloor colormap
            from matplotlib.colors import LinearSegmentedColormap
            seafloor_cmap = LinearSegmentedColormap.from_list('seafloor', 
                ['#2F2F2F', '#4A3C31', '#6B5344', '#8B7355', '#A08060'])
            
            surf = ax.plot_surface(X, Y, Z, cmap=seafloor_cmap, alpha=0.8, 
                                  linewidth=0, antialiased=True, zorder=1)
        except Exception as e:
            pass

    def _draw_terrain_contours(self, ax, terrain, bounds: Dict):
        """Draw terrain depth contours in 2D."""
        try:
            step = max(1, terrain.terrain_data.shape[0] // 50)
            x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
            y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
            Z = terrain.terrain_data[::step, ::step]
            X, Y = np.meshgrid(x, y)
            
            # Filled contours
            levels = np.linspace(Z.min(), Z.max(), 10)
            from matplotlib.colors import LinearSegmentedColormap
            depth_cmap = LinearSegmentedColormap.from_list('depth', 
                ['#1a365d', '#2c5282', '#3182ce', '#63b3ed', '#90cdf4'])
            
            cf = ax.contourf(X, Y, Z, levels=levels, cmap=depth_cmap, alpha=0.4)
            ax.contour(X, Y, Z, levels=levels, colors='#2c5282', linewidths=0.5, alpha=0.6)
            
            # Colorbar
            plt.colorbar(cf, ax=ax, label='Depth [m]', shrink=0.6, pad=0.02)
        except Exception as e:
            pass

    def _draw_current_field(self, ax, current, bounds: Dict):
        """Draw ocean current field with streamlines and eddy markers."""
        try:
            # Expand bounds to cover full visible area (include terrain extent)
            x_min, x_max = bounds['x']
            y_min, y_max = bounds['y']
            
            # Expand by 50% to ensure full coverage
            x_range = x_max - x_min
            y_range = y_max - y_min
            x_min -= x_range * 0.3
            x_max += x_range * 0.3
            y_min -= y_range * 0.3
            y_max += y_range * 0.3
            
            # Dense sampling for streamlines
            n_points = 35
            x = np.linspace(x_min, x_max, n_points)
            y = np.linspace(y_min, y_max, n_points)
            X, Y = np.meshgrid(x, y)
            U, V = np.zeros_like(X), np.zeros_like(Y)
            
            z_level = -20
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    pos = np.array([X[i, j], Y[i, j], z_level])
                    try:
                        if hasattr(current, 'get_velocity'):
                            vel = current.get_velocity(pos, 0)
                        elif callable(current):
                            state = np.zeros(12)
                            state[:3] = pos
                            vel = current(state)[:3]
                        else:
                            vel = np.zeros(3)
                        U[i, j] = vel[0]
                        V[i, j] = vel[1]
                    except:
                        pass
            
            speed = np.sqrt(U**2 + V**2)
            max_speed = speed.max()
            
            if max_speed > 0.01:
                # 1. Streamlines for flow visualization (better for showing vortices)
                try:
                    # Note: streamplot expects (M, N) arrays where x has N elements and y has M elements
                    strm = ax.streamplot(x, y, U.T, V.T, color=speed.T, cmap='coolwarm',
                                        density=2.0, linewidth=1.2, arrowsize=1.3,
                                        arrowstyle='->')
                    plt.colorbar(strm.lines, ax=ax, label='Speed [m/s]', shrink=0.5, pad=0.02)
                except Exception as e:
                    # Fallback to quiver if streamplot fails
                    skip = max(1, n_points // 10)
                    q = ax.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
                                 U[::skip, ::skip], V[::skip, ::skip],
                                 speed[::skip, ::skip], cmap='coolwarm',
                                 alpha=0.8, scale=20, width=0.005, headwidth=5)
                    plt.colorbar(q, ax=ax, label='Speed [m/s]', shrink=0.5, pad=0.02)
                
                # 2. Mark eddy centers with circles and labels
                self._mark_eddies(ax, current, bounds)
                
        except Exception as e:
            pass

    def _mark_eddies(self, ax, current, bounds: Dict):
        """Mark eddy centers on the plot."""
        try:
            # Try to get eddy information
            eddy_field = None
            if hasattr(current, 'eddy_field'):
                eddy_field = current.eddy_field
            elif hasattr(current, '_eddy_field'):
                eddy_field = current._eddy_field
            
            if eddy_field is not None and hasattr(eddy_field, 'eddies'):
                for eddy in eddy_field.eddies:
                    cx, cy = eddy.center[0], eddy.center[1]
                    # Check if within bounds
                    if bounds['x'][0] <= cx <= bounds['x'][1] and bounds['y'][0] <= cy <= bounds['y'][1]:
                        radius = eddy.radius
                        rotation = getattr(eddy, 'rotation', 1)  # 1=CCW, -1=CW
                        
                        # Draw eddy circle
                        theta = np.linspace(0, 2*np.pi, 50)
                        ex = cx + radius * np.cos(theta)
                        ey = cy + radius * np.sin(theta)
                        color = '#FF4500' if rotation > 0 else '#1E90FF'  # Orange=CCW, Blue=CW
                        ax.plot(ex, ey, color=color, linewidth=2, linestyle='--', alpha=0.8)
                        
                        # Mark center
                        marker = '↺' if rotation > 0 else '↻'
                        ax.scatter(cx, cy, c=color, s=150, marker='o', edgecolors='white', 
                                  linewidths=2, zorder=20)
                        ax.annotate(f'Eddy\n{radius:.0f}m', (cx, cy), textcoords='offset points',
                                   xytext=(10, 10), fontsize=8, color=color, fontweight='bold')
        except:
            pass

    def _draw_water_surface(self, ax, bounds: Dict):
        """Draw semi-transparent water surface at z=0."""
        x = np.linspace(bounds['x'][0], bounds['x'][1], 10)
        y = np.linspace(bounds['y'][0], bounds['y'][1], 10)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        ax.plot_surface(X, Y, Z, color='#60a5fa', alpha=0.3, linewidth=0, zorder=100)

    # =========================================================================
    # Public Interface
    # =========================================================================

    def update(self, env, action: np.ndarray = None):
        """Update history with current state."""
        self.history.update(env, action if action is not None else np.zeros(3))

    def reset(self):
        """Reset history."""
        self.history.reset()

    def close(self):
        """Close all figures."""
        plt.close('all')


# =============================================================================
# Convenience Functions
# =============================================================================

def plot_environment(env, save_path: Optional[str] = None, **kwargs) -> plt.Figure:
    """Quick visualization of environment."""
    return AUVVisualizer().plot_initial_state(env, save_path=save_path, **kwargs)

def create_visualizer(**kwargs) -> AUVVisualizer:
    """Create visualizer instance."""
    return AUVVisualizer(**kwargs)

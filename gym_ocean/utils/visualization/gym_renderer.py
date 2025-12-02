#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gymnasium-compatible renderer for gym_ocean environments.

This module provides real-time rendering capabilities for Gymnasium environments,
supporting both "human" mode (display window) and "rgb_array" mode (video recording).
"""

import time
from typing import Optional, Dict, Any
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for cross-platform compatibility
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import deque

# Import ocean visualization components
try:
    from ...utils.visualization.ocean_visualization import OCEAN_COLORS, set_ocean_style
except ImportError:
    # Fallback color scheme
    OCEAN_COLORS = {
        'deep_ocean': '#1e3a8a',
        'auv_track': '#dc2626',
        'reference_path': '#16a34a',
        'obstacle': '#9333ea',
        'energy_high': '#22c55e',
        'energy_mid': '#eab308',
        'energy_low': '#f97316',
        'text': '#111827'
    }
    def set_ocean_style():
        plt.style.use('seaborn-v0_8-whitegrid')


class GymRenderer:
    """
    Gymnasium-compatible renderer for AUV ocean navigation environments.
    
    Supports two rendering modes:
    - "human": Display matplotlib window with real-time updates
    - "rgb_array": Return numpy array for video recording
    
    Display Layout (2x3 grid):
    - Top-left: 3D trajectory (AUV path, reference path, obstacles)
    - Top-middle: Tracking error time series
    - Top-right: Actions (RL output)
    - Bottom-left: Velocity
    - Bottom-middle: Actuators (thrust, rudder, elevator)
    - Bottom-right: Key metrics panel (reward, progress, energy)
    """
    
    def __init__(self, render_mode: str = 'human', render_fps: int = 10):
        """
        Initialize the renderer.
        
        Args:
            render_mode: Rendering mode ('human' or 'rgb_array')
            render_fps: Target frames per second
        """
        self.render_mode = render_mode
        self.render_fps = render_fps
        
        # Display components
        self.fig = None
        self.axes = {}
        self.lines = {}
        self.texts = {}
        
        # Frame control
        self.frame_count = 0
        self.last_render_time = 0
        self._last_frame = None  # Cache for rgb_array mode
        
        # Data history for plotting
        self.history_length = 500  # Keep last 500 steps
        self.time_history = deque(maxlen=self.history_length)
        self.position_history = deque(maxlen=self.history_length)  # For trajectory
        self.error_history = deque(maxlen=self.history_length)
        self.velocity_history = deque(maxlen=self.history_length)
        self.action_history = deque(maxlen=self.history_length)
        self.actuator_history = deque(maxlen=self.history_length)
        self.reward_history = deque(maxlen=self.history_length)
        
        # Static elements cache (for performance)
        self._path_cached = False
        self._obstacles_cached = False
        
        # Initialize display if in human mode
        if self.render_mode == 'human':
            plt.ion()  # Interactive mode
    
    def setup_display(self, env):
        """
        Initialize the display window.
        
        This is called only once on the first render() call.
        
        Args:
            env: The environment instance
        """
        if self.fig is not None:
            return  # Already set up
        
        # Set ocean visualization style
        set_ocean_style()
        
        # Create figure with 2x3 layout
        self.fig = plt.figure(figsize=(20, 10))
        self.fig.suptitle('AUV Ocean Navigation - Real-time Monitor', 
                         fontsize=16, fontweight='bold')
        
        # Create subplots (2 rows, 3 columns)
        # Top-left: 3D trajectory
        self.axes['3d'] = self.fig.add_subplot(2, 3, 1, projection='3d')
        self.axes['3d'].set_title('3D Trajectory')
        self.axes['3d'].set_xlabel('North (m)')
        self.axes['3d'].set_ylabel('East (m)')
        self.axes['3d'].set_zlabel('Depth (m)')
        
        # Top-middle: Tracking error
        self.axes['error'] = self.fig.add_subplot(2, 3, 2)
        self.axes['error'].set_title('Tracking Error')
        self.axes['error'].set_xlabel('Time (s)')
        self.axes['error'].set_ylabel('Error (m)')
        self.axes['error'].grid(True, alpha=0.3)
        
        # Top-right: Actions (RL output)
        self.axes['action'] = self.fig.add_subplot(2, 3, 3)
        self.axes['action'].set_title('RL Actions')
        self.axes['action'].set_xlabel('Time (s)')
        self.axes['action'].set_ylabel('Action Value')
        self.axes['action'].grid(True, alpha=0.3)
        
        # Bottom-left: Velocity
        self.axes['velocity'] = self.fig.add_subplot(2, 3, 4)
        self.axes['velocity'].set_title('Velocity')
        self.axes['velocity'].set_xlabel('Time (s)')
        self.axes['velocity'].set_ylabel('Speed (m/s)')
        self.axes['velocity'].grid(True, alpha=0.3)
        
        # Bottom-middle: Actuators
        self.axes['actuator'] = self.fig.add_subplot(2, 3, 5)
        self.axes['actuator'].set_title('Actuators')
        self.axes['actuator'].set_xlabel('Time (s)')
        self.axes['actuator'].set_ylabel('Value')
        self.axes['actuator'].grid(True, alpha=0.3)
        
        # Bottom-right: Metrics panel
        self.axes['metrics'] = self.fig.add_subplot(2, 3, 6)
        self.axes['metrics'].set_title('Performance Metrics')
        self.axes['metrics'].axis('off')
        
        # Initialize line objects
        self._initialize_lines()
        
        plt.tight_layout()
        
        # For human mode, show the window
        if self.render_mode == 'human':
            plt.show(block=False)
            plt.pause(0.001)
    
    def _initialize_lines(self):
        """Initialize empty line objects for efficient updating."""
        # 3D trajectory lines
        self.lines['trajectory'], = self.axes['3d'].plot3D(
            [], [], [], color=OCEAN_COLORS['auv_track'], 
            linewidth=2, label='AUV Path'
        )
        self.lines['current_pos'] = self.axes['3d'].scatter(
            [], [], [], c='red', s=100, marker='o', label='Current'
        )
        
        # Error lines
        self.lines['cross_track_error'], = self.axes['error'].plot(
            [], [], color=OCEAN_COLORS['auv_track'], 
            linewidth=2, label='Cross-track Error'
        )
        
        # Action lines (RL outputs)
        self.lines['action_thrust'], = self.axes['action'].plot(
            [], [], color='#e74c3c', linewidth=1.5, label='Thrust [0,1]'
        )
        self.lines['action_rudder'], = self.axes['action'].plot(
            [], [], color='#3498db', linewidth=1.5, label='Rudder [-1,1]'
        )
        self.lines['action_elevator'], = self.axes['action'].plot(
            [], [], color='#2ecc71', linewidth=1.5, label='Elevator [-1,1]'
        )
        
        # Velocity lines
        self.lines['velocity_u'], = self.axes['velocity'].plot(
            [], [], color='#e74c3c', linewidth=1.5, label='Surge (u)'
        )
        self.lines['velocity_v'], = self.axes['velocity'].plot(
            [], [], color='#3498db', linewidth=1.5, label='Sway (v)', alpha=0.7
        )
        self.lines['velocity_w'], = self.axes['velocity'].plot(
            [], [], color='#2ecc71', linewidth=1.5, label='Heave (w)', alpha=0.7
        )
        
        # Actuator lines (physical states)
        self.lines['actuator_n'], = self.axes['actuator'].plot(
            [], [], color='#e74c3c', linewidth=1.5, label='Thrust (RPM/10 or N)'
        )
        self.lines['actuator_rudder'], = self.axes['actuator'].plot(
            [], [], color='#3498db', linewidth=1.5, label='Rudder (deg)'
        )
        self.lines['actuator_elevator'], = self.axes['actuator'].plot(
            [], [], color='#2ecc71', linewidth=1.5, label='Elevator (deg)'
        )
        
        # Metrics text
        self.texts['metrics'] = self.axes['metrics'].text(
            0.1, 0.5, '', transform=self.axes['metrics'].transAxes,
            fontsize=11, verticalalignment='center', family='monospace'
        )
        
        # Add legends
        self.axes['3d'].legend(loc='upper right', fontsize=8)
        self.axes['error'].legend(loc='upper right', fontsize=8)
        self.axes['action'].legend(loc='upper right', fontsize=8)
        self.axes['velocity'].legend(loc='upper right', fontsize=8)
        self.axes['actuator'].legend(loc='upper right', fontsize=8)
    
    def render(self, env) -> Optional[np.ndarray]:
        """
        Render the current state of the environment.
        
        Args:
            env: The environment instance
            
        Returns:
            np.ndarray if render_mode is 'rgb_array', None otherwise
        """
        # Frame rate control
        current_time = time.time()
        time_since_last_render = current_time - self.last_render_time
        min_frame_time = 1.0 / self.render_fps
        
        if time_since_last_render < min_frame_time:
            # Skip this frame to maintain target FPS
            if self.render_mode == 'rgb_array':
                return self._last_frame
            return None
        
        self.last_render_time = current_time
        
        # Setup display on first call
        if self.fig is None:
            self.setup_display(env)
        
        # Get render data from environment
        render_data = self._get_render_data(env)
        
        # Update all subplots
        self._update_3d_trajectory(render_data)
        self._update_tracking_error(render_data)
        self._update_actions(render_data)
        self._update_velocity(render_data)
        self._update_actuators(render_data)
        self._update_metrics_panel(render_data)
        
        # Update display
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        # Return based on render mode
        if self.render_mode == 'rgb_array':
            # Convert canvas to numpy array
            frame = self._fig_to_array()
            self._last_frame = frame
            return frame
        elif self.render_mode == 'human':
            plt.pause(0.001)
            return None
        
        return None
    
    def _get_render_data(self, env) -> Dict[str, Any]:
        """
        Extract all necessary data from environment for rendering.
        
        Args:
            env: The environment instance
            
        Returns:
            Dictionary containing render data
        """
        data = {
            'position': np.zeros(3),
            'velocity': np.zeros(3),
            'attitude': np.zeros(3),
            'path': None,
            'obstacles': [],
            'cross_track_error': 0.0,
            'heading_error': 0.0,
            'step_count': 0,
            'total_reward': 0.0,
            'current_time': 0.0,
            'action': np.zeros(3),
            'actuators': {'n': 0.0, 'delta_r': 0.0, 'delta_s': 0.0},
        }
        
        # Extract vehicle state
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            data['position'] = env.vehicle.position.copy()
            data['velocity'] = env.vehicle.velocity.copy()
            data['attitude'] = env.vehicle.attitude.copy()
            
            # Extract actuator states (统一命名为 n, delta_r, delta_s)
            if hasattr(env.vehicle, 'actuators'):
                actuators = env.vehicle.actuators
                # Support different actuator implementations
                if hasattr(actuators, 'n'):  # Remus100: n (RPM), delta_r, delta_s
                    data['actuators'] = {
                        'n': actuators.n,
                        'delta_r': actuators.delta_r,
                        'delta_s': actuators.delta_s,
                    }
                elif hasattr(actuators, 'thrust'):  # NTNU: thrust (N), rudder_angle, elevator_angle
                    # Convert NTNU thrust to equivalent "RPM-like" value for display
                    # NTNU thrust range: 0-14N, map to 0-140 for display consistency
                    data['actuators'] = {
                        'n': actuators.thrust * 10.0,  # Scale for display (0-14N -> 0-140)
                        'delta_r': actuators.rudder_angle,
                        'delta_s': actuators.elevator_angle,
                    }
        
        # Extract environment elements
        if hasattr(env, 'path'):
            data['path'] = env.path
        if hasattr(env, 'obstacles'):
            data['obstacles'] = env.obstacles
        
        # Extract tracking errors
        if hasattr(env, 'path_follower') and env.path_follower is not None:
            data['cross_track_error'] = getattr(env.path_follower, 'cross_track_error', 0.0)
            data['heading_error'] = getattr(env.path_follower, 'heading_error', 0.0)
        
        # Extract episode info
        if hasattr(env, 'episode_manager') and env.episode_manager is not None:
            data['step_count'] = getattr(env.episode_manager, 'step_count', 0)
            # Fix: use cumulative_reward instead of total_reward
            data['total_reward'] = getattr(env.episode_manager, 'cumulative_reward', 0.0)
            
            # Get action history
            if hasattr(env.episode_manager, 'action_history') and len(env.episode_manager.action_history) > 0:
                data['action'] = env.episode_manager.action_history[-1].copy()
            
            # Get state history for trajectory
            if hasattr(env.episode_manager, 'state_history'):
                data['history'] = {'positions': []}
                for state in env.episode_manager.state_history:
                    data['history']['positions'].append(state[0:3])  # Extract position [x, y, z]
        
        # Use base env's episode_return if available (more reliable)
        if hasattr(env, '_episode_return'):
            data['total_reward'] = env._episode_return
        
        # Calculate current time
        step_size = env.config.get('step_size', 0.1) if hasattr(env, 'config') else 0.1
        data['current_time'] = data['step_count'] * step_size
        
        # Update history deques
        self.time_history.append(data['current_time'])
        self.position_history.append(data['position'].copy())
        self.error_history.append(data['cross_track_error'])
        self.velocity_history.append(data['velocity'])
        self.action_history.append(data['action'])
        self.actuator_history.append([
            data['actuators']['n'] / 10.0,  # Scale for display: Remus(RPM/10), NTNU(N)
            np.rad2deg(data['actuators']['delta_r']),  # Rudder angle (degrees)
            np.rad2deg(data['actuators']['delta_s'])   # Elevator/stern plane (degrees)
        ])
        
        return data
    
    def _update_3d_trajectory(self, data: Dict[str, Any]):
        """Update the 3D trajectory subplot."""
        ax = self.axes['3d']
        
        # Clear only if needed (for dynamic elements)
        if not self._path_cached or not self._obstacles_cached:
            ax.clear()
            ax.set_title('3D Trajectory')
            ax.set_xlabel('North (m)')
            ax.set_ylabel('East (m)')
            ax.set_zlabel('Depth (m)')
            
            # Draw reference path
            if data['path'] is not None:
                path = data['path']
                
                # Sample the path densely to show smooth curve (especially for QPMI)
                if hasattr(path, 'length') and hasattr(path, 'us'):
                    # QPMI path - sample the quadratic curve densely
                    num_samples = 200  # Dense sampling for smooth visualization
                    u_samples = np.linspace(path.us[0], path.us[-1], num_samples)
                    path_points = np.array([path(u) for u in u_samples])
                    
                    ax.plot3D(path_points[:, 0], path_points[:, 1], path_points[:, 2],
                             color=OCEAN_COLORS['reference_path'],
                             linewidth=2, linestyle='--', alpha=0.7,
                             label='Reference Path')
                    
                    # Mark key waypoints
                    if hasattr(path, 'waypoints'):
                        wps = np.asarray(path.waypoints)
                        ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2],
                                   color=OCEAN_COLORS['reference_path'],
                                   s=50, marker='^', alpha=0.8,
                                   edgecolors='white', linewidths=1.5)
                
                elif hasattr(path, 'waypoints'):
                    # Simple path - just connect waypoints
                    wps = np.asarray(path.waypoints)
                    ax.plot3D(wps[:, 0], wps[:, 1], wps[:, 2],
                             color=OCEAN_COLORS['reference_path'],
                             linewidth=2, linestyle='--', alpha=0.7,
                             label='Reference Path')
                    ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2],
                               color=OCEAN_COLORS['reference_path'],
                               s=30, marker='^', alpha=0.8)
            
            # Draw obstacles
            for i, obs in enumerate(data['obstacles']):
                # Get obstacle position and radius
                # Support both old (N/E/D/r) and new (position/radius) interfaces
                if hasattr(obs, 'position') and hasattr(obs, 'radius'):
                    pos = obs.position
                    radius = obs.radius
                elif hasattr(obs, 'N') and hasattr(obs, 'r'):
                    pos = np.array([obs.N, obs.E, obs.D])
                    radius = obs.r
                else:
                    continue  # Skip if obstacle has no recognized interface

                # Create sphere
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x = radius * np.outer(np.cos(u), np.sin(v)) + pos[0]
                y = radius * np.outer(np.sin(u), np.sin(v)) + pos[1]
                z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + pos[2]

                ax.plot_surface(x, y, z, color=OCEAN_COLORS['obstacle'],
                               alpha=0.4, shade=True)
            
            self._path_cached = True
            self._obstacles_cached = True
        
        # Draw AUV trajectory (history) - use our own position_history deque
        if len(self.position_history) > 1:
            positions = np.array(self.position_history)
            # Redraw trajectory line
            if 'traj_line' in self.lines:
                self.lines['traj_line'].remove()
            self.lines['traj_line'], = ax.plot3D(
                positions[:, 0], positions[:, 1], positions[:, 2],
                color=OCEAN_COLORS['auv_track'], linewidth=2.5, alpha=0.8,
                label='AUV Trajectory'
            )
        
        # Draw current position
        pos = data['position']
        if 'current_marker' in self.lines:
            self.lines['current_marker'].remove()
        self.lines['current_marker'] = ax.scatter3D(
            [pos[0]], [pos[1]], [pos[2]],
            c='red', s=150, marker='o', edgecolors='white', linewidths=2
        )
        
        # Set aspect and view
        ax.set_box_aspect([1, 1, 0.5])
        ax.view_init(elev=20, azim=-45)
    
    def _update_tracking_error(self, data: Dict[str, Any]):
        """Update the tracking error subplot."""
        if len(self.time_history) < 2:
            return
        
        times = np.array(self.time_history)
        errors = np.array(self.error_history)
        
        # Update line data
        self.lines['cross_track_error'].set_data(times, errors)
        
        # Update axis limits
        self.axes['error'].set_xlim([times[0], times[-1]])
        error_range = errors.max() - errors.min()
        padding = max(error_range * 0.1, 0.5)
        self.axes['error'].set_ylim([errors.min() - padding, errors.max() + padding])
        
        # Add zero reference line
        self.axes['error'].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    def _update_actions(self, data: Dict[str, Any]):
        """Update the RL actions subplot."""
        if len(self.time_history) < 2:
            return
        
        times = np.array(self.time_history)
        actions = np.array(self.action_history)
        
        # Update action lines
        self.lines['action_thrust'].set_data(times, actions[:, 0])
        self.lines['action_rudder'].set_data(times, actions[:, 1])
        self.lines['action_elevator'].set_data(times, actions[:, 2])
        
        # Update axis limits
        self.axes['action'].set_xlim([times[0], times[-1]])
        self.axes['action'].set_ylim([-1.2, 1.2])
        
        # Add zero reference line
        self.axes['action'].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    def _update_velocity(self, data: Dict[str, Any]):
        """Update the velocity subplot."""
        if len(self.time_history) < 2:
            return
        
        times = np.array(self.time_history)
        velocities = np.array(self.velocity_history)
        
        # Update velocity lines
        self.lines['velocity_u'].set_data(times, velocities[:, 0])
        self.lines['velocity_v'].set_data(times, velocities[:, 1])
        self.lines['velocity_w'].set_data(times, velocities[:, 2])
        
        # Update axis limits
        self.axes['velocity'].set_xlim([times[0], times[-1]])
        vel_min = velocities.min()
        vel_max = velocities.max()
        padding = max((vel_max - vel_min) * 0.1, 0.2)
        self.axes['velocity'].set_ylim([vel_min - padding, vel_max + padding])
        
        # Add zero reference line
        self.axes['velocity'].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    def _update_actuators(self, data: Dict[str, Any]):
        """Update the actuators subplot."""
        if len(self.time_history) < 2:
            return
        
        times = np.array(self.time_history)
        actuators = np.array(self.actuator_history)
        
        # Update actuator lines
        self.lines['actuator_n'].set_data(times, actuators[:, 0])
        self.lines['actuator_rudder'].set_data(times, actuators[:, 1])
        self.lines['actuator_elevator'].set_data(times, actuators[:, 2])
        
        # Update axis limits
        self.axes['actuator'].set_xlim([times[0], times[-1]])
        act_min = actuators.min()
        act_max = actuators.max()
        padding = max((act_max - act_min) * 0.1, 5.0)
        self.axes['actuator'].set_ylim([act_min - padding, act_max + padding])
        
        # Add zero reference line
        self.axes['actuator'].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    def _update_metrics_panel(self, data: Dict[str, Any]):
        """Update the metrics panel."""
        # Format metrics text
        metrics_text = (
            f"╔══════════════════════════════════╗\n"
            f"║  PERFORMANCE METRICS             ║\n"
            f"╠══════════════════════════════════╣\n"
            f"║  Steps:          {data['step_count']:6d}         ║\n"
            f"║  Time:           {data['current_time']:6.1f} s       ║\n"
            f"║  Total Reward:   {data['total_reward']:8.2f}     ║\n"
            f"╠══════════════════════════════════╣\n"
            f"║  Position (NED):                 ║\n"
            f"║    N: {data['position'][0]:8.2f} m            ║\n"
            f"║    E: {data['position'][1]:8.2f} m            ║\n"
            f"║    D: {data['position'][2]:8.2f} m            ║\n"
            f"╠══════════════════════════════════╣\n"
            f"║  Tracking Error:                 ║\n"
            f"║    Cross-track: {abs(data['cross_track_error']):6.2f} m     ║\n"
            f"║    Heading:     {abs(np.rad2deg(data['heading_error'])):6.2f}°      ║\n"
            f"╠══════════════════════════════════╣\n"
            f"║  Velocity (m/s):                 ║\n"
            f"║    u: {data['velocity'][0]:6.2f}                 ║\n"
            f"║    v: {data['velocity'][1]:6.2f}                 ║\n"
            f"║    w: {data['velocity'][2]:6.2f}                 ║\n"
            f"╚══════════════════════════════════╝"
        )
        
        self.texts['metrics'].set_text(metrics_text)
    
    def _fig_to_array(self) -> np.ndarray:
        """
        Convert matplotlib figure to numpy RGB array.
        
        Returns:
            RGB image as numpy array (height, width, 3)
        """
        # Draw the canvas
        self.fig.canvas.draw()
        
        # Get the RGBA buffer from the figure
        buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
        
        # Get canvas dimensions
        width, height = self.fig.canvas.get_width_height()
        
        # Reshape to image array
        img = buf.reshape(height, width, 3)
        
        return img
    
    def reset(self):
        """Reset the renderer state (called on env.reset())."""
        # Clear history
        self.time_history.clear()
        self.position_history.clear()
        self.error_history.clear()
        self.velocity_history.clear()
        self.action_history.clear()
        self.actuator_history.clear()
        self.reward_history.clear()
        
        # Reset cache flags
        self._path_cached = False
        self._obstacles_cached = False
        
        # Reset frame counter
        self.frame_count = 0
    
    def close(self):
        """Close the display window and cleanup resources."""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.axes = {}
            self.lines = {}
            self.texts = {}
        
        # Turn off interactive mode
        if self.render_mode == 'human':
            plt.ioff()


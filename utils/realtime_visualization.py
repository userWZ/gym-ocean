#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time Visualization System for Gym-Ocean
实时可视化系统

This module provides real-time visualization capabilities for the AUV simulation,
including 3D trajectory plotting, performance metrics, and interactive controls.

Features:
    - Real-time 3D trajectory visualization
    - Live performance metrics dashboard
    - Interactive camera controls
    - Multi-window display system
    - Recording and playback capabilities
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec
from collections import deque
import time


class RealtimeVisualizer:
    """
    Real-time visualization system for AUV simulation
    """

    def __init__(self, env, history_length=500, update_interval=50):
        """
        Initialize the real-time visualizer

        Args:
            env: Gym-Ocean environment instance
            history_length: Number of points to keep in trajectory history
            update_interval: Update interval in milliseconds
        """
        self.env = env
        self.history_length = history_length
        self.update_interval = update_interval

        # Data storage
        self.position_history = deque(maxlen=history_length)
        self.attitude_history = deque(maxlen=history_length)
        self.velocity_history = deque(maxlen=history_length)
        self.control_history = deque(maxlen=history_length)
        self.error_history = deque(maxlen=history_length)
        self.reward_history = deque(maxlen=history_length)
        self.time_history = deque(maxlen=history_length)

        # Performance metrics
        self.total_reward = 0
        self.episode_count = 0
        self.collision_count = 0
        self.success_count = 0

        # Initialize figure and axes
        self.fig = None
        self.axes = {}
        self.lines = {}
        self.texts = {}

        # Animation
        self.animation = None
        self.is_paused = False
        self.is_recording = False
        self.recorded_data = []

    def setup_figure(self):
        """
        Set up the visualization figure with multiple subplots
        """
        # Create figure with custom layout
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.suptitle('AUV Real-time Simulation Monitor', fontsize=16, fontweight='bold')

        # Create grid specification
        gs = gridspec.GridSpec(3, 3, figure=self.fig,
                              width_ratios=[2, 1, 1],
                              height_ratios=[2, 1, 1])

        # 3D trajectory plot (large, left side)
        self.axes['3d'] = self.fig.add_subplot(gs[:, 0], projection='3d')
        self.axes['3d'].set_title('3D Trajectory')
        self.axes['3d'].set_xlabel('North (m)')
        self.axes['3d'].set_ylabel('East (m)')
        self.axes['3d'].set_zlabel('Depth (m)')

        # Attitude plot (top right)
        self.axes['attitude'] = self.fig.add_subplot(gs[0, 1])
        self.axes['attitude'].set_title('Attitude')
        self.axes['attitude'].set_ylabel('Angle (rad)')
        self.axes['attitude'].grid(True)

        # Velocity plot (top right)
        self.axes['velocity'] = self.fig.add_subplot(gs[0, 2])
        self.axes['velocity'].set_title('Velocity')
        self.axes['velocity'].set_ylabel('Speed (m/s)')
        self.axes['velocity'].grid(True)

        # Control inputs plot (middle right)
        self.axes['control'] = self.fig.add_subplot(gs[1, 1])
        self.axes['control'].set_title('Control Inputs')
        self.axes['control'].set_ylabel('Normalized Input')
        self.axes['control'].grid(True)

        # Tracking error plot (middle right)
        self.axes['error'] = self.fig.add_subplot(gs[1, 2])
        self.axes['error'].set_title('Tracking Error')
        self.axes['error'].set_ylabel('Error (m)')
        self.axes['error'].grid(True)

        # Reward plot (bottom right)
        self.axes['reward'] = self.fig.add_subplot(gs[2, 1])
        self.axes['reward'].set_title('Cumulative Reward')
        self.axes['reward'].set_xlabel('Time (s)')
        self.axes['reward'].set_ylabel('Reward')
        self.axes['reward'].grid(True)

        # Performance metrics text (bottom right)
        self.axes['metrics'] = self.fig.add_subplot(gs[2, 2])
        self.axes['metrics'].axis('off')
        self.axes['metrics'].set_title('Performance Metrics')

        # Initialize lines for real-time plotting
        self._initialize_plot_lines()

        # Add control buttons
        self._add_control_buttons()

        plt.tight_layout()

    def _initialize_plot_lines(self):
        """
        Initialize empty lines for real-time data plotting
        """
        # 3D trajectory lines
        self.lines['trajectory'], = self.axes['3d'].plot3D([], [], [], 'b-', linewidth=2, label='AUV Path')
        self.lines['current_pos'] = self.axes['3d'].scatter([], [], [], c='r', s=100, marker='o', label='Current Position')

        # Plot reference path and obstacles if available
        if hasattr(self.env, 'path'):
            self._plot_reference_path()
        if hasattr(self.env, 'obstacles'):
            self._plot_obstacles()

        # Attitude lines
        self.lines['roll'], = self.axes['attitude'].plot([], [], 'r-', label='Roll')
        self.lines['pitch'], = self.axes['attitude'].plot([], [], 'g-', label='Pitch')
        self.lines['yaw'], = self.axes['attitude'].plot([], [], 'b-', label='Yaw')
        self.axes['attitude'].legend(loc='upper right', fontsize=8)

        # Velocity lines
        self.lines['u'], = self.axes['velocity'].plot([], [], 'r-', label='u')
        self.lines['v'], = self.axes['velocity'].plot([], [], 'g-', label='v')
        self.lines['w'], = self.axes['velocity'].plot([], [], 'b-', label='w')
        self.axes['velocity'].legend(loc='upper right', fontsize=8)

        # Control lines
        self.lines['thrust'], = self.axes['control'].plot([], [], 'r-', label='Thrust')
        self.lines['rudder'], = self.axes['control'].plot([], [], 'g-', label='Rudder')
        self.lines['elevator'], = self.axes['control'].plot([], [], 'b-', label='Elevator')
        self.axes['control'].legend(loc='upper right', fontsize=8)

        # Error lines
        self.lines['cross_track'], = self.axes['error'].plot([], [], 'r-', label='Cross-track')
        self.lines['vertical'], = self.axes['error'].plot([], [], 'b-', label='Vertical')
        self.axes['error'].legend(loc='upper right', fontsize=8)

        # Reward line
        self.lines['reward'], = self.axes['reward'].plot([], [], 'g-', linewidth=2)

        # Performance metrics text
        metrics_text = (
            f"Episode: {self.episode_count}\n"
            f"Total Reward: {self.total_reward:.2f}\n"
            f"Collisions: {self.collision_count}\n"
            f"Success Rate: {0:.1%}\n"
            f"Avg Speed: {0:.2f} m/s\n"
            f"Path Progress: {0:.1%}"
        )
        self.texts['metrics'] = self.axes['metrics'].text(0.1, 0.5, metrics_text,
                                                          transform=self.axes['metrics'].transAxes,
                                                          fontsize=10, verticalalignment='center')

    def _plot_reference_path(self):
        """
        Plot the reference path
        """
        if hasattr(self.env, 'path'):
            # Sample points along the path
            path_points = []
            for s in np.linspace(0, self.env.path.length, 100):
                point = self.env.path(s)
                path_points.append(point)
            path_points = np.array(path_points)

            self.axes['3d'].plot3D(path_points[:, 0], path_points[:, 1], path_points[:, 2],
                                   'g--', linewidth=1, alpha=0.6, label='Reference Path')

            # Plot waypoints
            if hasattr(self.env.path, 'waypoints'):
                wps = self.env.path.waypoints
                self.axes['3d'].scatter(wps[:, 0], wps[:, 1], wps[:, 2],
                                       c='g', s=50, marker='^', label='Waypoints')

    def _plot_obstacles(self):
        """
        Plot obstacles in the environment
        """
        if hasattr(self.env, 'obstacles'):
            for obstacle in self.env.obstacles:
                # Create sphere for each obstacle
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x = obstacle.radius * np.outer(np.cos(u), np.sin(v)) + obstacle.position[0]
                y = obstacle.radius * np.outer(np.sin(u), np.sin(v)) + obstacle.position[1]
                z = obstacle.radius * np.outer(np.ones(np.size(u)), np.cos(v)) + obstacle.position[2]

                self.axes['3d'].plot_surface(x, y, z, color='r', alpha=0.3)

    def _add_control_buttons(self):
        """
        Add interactive control buttons
        """
        from matplotlib.widgets import Button

        # Pause button
        ax_pause = plt.axes([0.7, 0.02, 0.08, 0.03])
        self.btn_pause = Button(ax_pause, 'Pause')
        self.btn_pause.on_clicked(self.toggle_pause)

        # Reset view button
        ax_reset = plt.axes([0.79, 0.02, 0.08, 0.03])
        self.btn_reset = Button(ax_reset, 'Reset View')
        self.btn_reset.on_clicked(self.reset_view)

        # Record button
        ax_record = plt.axes([0.88, 0.02, 0.08, 0.03])
        self.btn_record = Button(ax_record, 'Record')
        self.btn_record.on_clicked(self.toggle_recording)

    def update(self, obs, action, reward, info):
        """
        Update visualization with new data

        Args:
            obs: Current observation
            action: Action taken
            reward: Reward received
            info: Additional information
        """
        # Extract state information
        state = self.env.vessel.state if hasattr(self.env, 'vessel') else np.zeros(12)
        position = state[0:3]
        attitude = state[3:6]
        velocity = state[6:9]

        # Update data history
        current_time = len(self.time_history) * self.env.step_size if hasattr(self.env, 'step_size') else len(self.time_history) * 0.1

        self.position_history.append(position)
        self.attitude_history.append(attitude)
        self.velocity_history.append(velocity)
        self.control_history.append(action)
        self.error_history.append([info.get('cross_track_error', 0), info.get('vertical_error', 0)])
        self.reward_history.append(self.total_reward + reward)
        self.time_history.append(current_time)

        # Update total reward
        self.total_reward += reward

        # Update collision and success counts
        if info.get('collision', False):
            self.collision_count += 1
        if info.get('success', False):
            self.success_count += 1

        # Record data if recording
        if self.is_recording:
            self.recorded_data.append({
                'time': current_time,
                'position': position.copy(),
                'attitude': attitude.copy(),
                'velocity': velocity.copy(),
                'action': action.copy(),
                'reward': reward,
                'info': info.copy()
            })

    def animate(self, frame):
        """
        Animation update function

        Args:
            frame: Frame number
        """
        if self.is_paused or len(self.position_history) < 2:
            return

        # Convert histories to arrays
        positions = np.array(self.position_history)
        attitudes = np.array(self.attitude_history)
        velocities = np.array(self.velocity_history)
        controls = np.array(self.control_history)
        errors = np.array(self.error_history)
        rewards = np.array(self.reward_history)
        times = np.array(self.time_history)

        # Update 3D trajectory
        self.lines['trajectory'].set_data_3d(positions[:, 0], positions[:, 1], positions[:, 2])
        if len(positions) > 0:
            self.lines['current_pos']._offsets3d = ([positions[-1, 0]], [positions[-1, 1]], [positions[-1, 2]])

        # Update attitude plots
        self.lines['roll'].set_data(times, attitudes[:, 0])
        self.lines['pitch'].set_data(times, attitudes[:, 1])
        self.lines['yaw'].set_data(times, attitudes[:, 2])

        # Update velocity plots
        self.lines['u'].set_data(times, velocities[:, 0])
        self.lines['v'].set_data(times, velocities[:, 1])
        self.lines['w'].set_data(times, velocities[:, 2])

        # Update control plots
        if len(controls) > 0:
            self.lines['thrust'].set_data(times, controls[:, 0])
            self.lines['rudder'].set_data(times, controls[:, 1])
            self.lines['elevator'].set_data(times, controls[:, 2])

        # Update error plots
        if len(errors) > 0:
            self.lines['cross_track'].set_data(times, errors[:, 0])
            self.lines['vertical'].set_data(times, errors[:, 1])

        # Update reward plot
        self.lines['reward'].set_data(times, rewards)

        # Update axis limits
        self._update_axis_limits()

        # Update performance metrics
        self._update_metrics_text()

        return list(self.lines.values()) + list(self.texts.values())

    def _update_axis_limits(self):
        """
        Update axis limits based on current data
        """
        if len(self.time_history) > 0:
            time_range = [min(self.time_history), max(self.time_history)]

            # Update time-based plots
            for ax_name in ['attitude', 'velocity', 'control', 'error', 'reward']:
                self.axes[ax_name].set_xlim(time_range)

            # Update y-axis limits with some padding
            self._autoscale_y_axis('attitude', self.attitude_history)
            self._autoscale_y_axis('velocity', self.velocity_history)
            self._autoscale_y_axis('control', self.control_history)
            self._autoscale_y_axis('error', self.error_history)
            self._autoscale_y_axis('reward', self.reward_history)

    def _autoscale_y_axis(self, ax_name, data):
        """
        Auto-scale y-axis with padding
        """
        if len(data) > 0:
            data_array = np.array(data)
            if data_array.ndim == 1:
                data_min, data_max = data_array.min(), data_array.max()
            else:
                data_min, data_max = data_array.min(), data_array.max()

            padding = (data_max - data_min) * 0.1 if data_max != data_min else 0.5
            self.axes[ax_name].set_ylim([data_min - padding, data_max + padding])

    def _update_metrics_text(self):
        """
        Update performance metrics display
        """
        success_rate = (self.success_count / max(self.episode_count, 1)) * 100

        # Calculate average speed
        avg_speed = 0
        if len(self.velocity_history) > 0:
            velocities = np.array(self.velocity_history)
            speeds = np.linalg.norm(velocities, axis=1)
            avg_speed = np.mean(speeds)

        # Calculate path progress (if available)
        path_progress = 0
        if hasattr(self.env, 'progress'):
            path_progress = self.env.progress * 100

        metrics_text = (
            f"Episode: {self.episode_count}\n"
            f"Total Reward: {self.total_reward:.2f}\n"
            f"Collisions: {self.collision_count}\n"
            f"Success Rate: {success_rate:.1f}%\n"
            f"Avg Speed: {avg_speed:.2f} m/s\n"
            f"Path Progress: {path_progress:.1f}%"
        )
        self.texts['metrics'].set_text(metrics_text)

    def toggle_pause(self, event=None):
        """
        Toggle pause state
        """
        self.is_paused = not self.is_paused
        self.btn_pause.label.set_text('Resume' if self.is_paused else 'Pause')

    def reset_view(self, event=None):
        """
        Reset 3D view to default
        """
        self.axes['3d'].view_init(elev=20, azim=45)
        self.fig.canvas.draw_idle()

    def toggle_recording(self, event=None):
        """
        Toggle recording state
        """
        self.is_recording = not self.is_recording
        if self.is_recording:
            self.btn_record.label.set_text('Stop Rec')
            self.recorded_data = []
        else:
            self.btn_record.label.set_text('Record')
            if len(self.recorded_data) > 0:
                self.save_recording()

    def save_recording(self):
        """
        Save recorded data to file
        """
        import pickle
        import datetime

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"auv_recording_{timestamp}.pkl"

        with open(filename, 'wb') as f:
            pickle.dump(self.recorded_data, f)

        print(f"Recording saved to {filename}")

    def reset(self):
        """
        Reset visualization for new episode
        """
        # Clear histories
        self.position_history.clear()
        self.attitude_history.clear()
        self.velocity_history.clear()
        self.control_history.clear()
        self.error_history.clear()
        self.reward_history.clear()
        self.time_history.clear()

        # Reset metrics
        self.total_reward = 0
        self.episode_count += 1

        # Clear plot lines
        for line_name, line in self.lines.items():
            if line_name != 'current_pos':
                if hasattr(line, 'set_data_3d'):
                    line.set_data_3d([], [], [])
                elif hasattr(line, 'set_data'):
                    line.set_data([], [])

    def start(self):
        """
        Start the real-time visualization
        """
        self.setup_figure()
        self.animation = FuncAnimation(self.fig, self.animate,
                                      interval=self.update_interval,
                                      blit=False, cache_frame_data=False)
        plt.show(block=False)

    def stop(self):
        """
        Stop the visualization
        """
        if self.animation:
            self.animation.event_source.stop()
        plt.close(self.fig)


class PerformanceMonitor:
    """
    Performance monitoring dashboard for training analysis
    """

    def __init__(self, window_size=100):
        """
        Initialize performance monitor

        Args:
            window_size: Size of moving average window
        """
        self.window_size = window_size

        # Metrics storage
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = deque(maxlen=window_size)
        self.collision_rates = deque(maxlen=window_size)

        # Setup figure
        self.fig = None
        self.axes = {}
        self.lines = {}

    def setup_figure(self):
        """
        Set up the performance monitoring figure
        """
        self.fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.suptitle('Training Performance Monitor', fontsize=16, fontweight='bold')

        # Episode rewards
        self.axes['rewards'] = ax1
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.grid(True)

        # Episode lengths
        self.axes['lengths'] = ax2
        ax2.set_title('Episode Lengths')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Steps')
        ax2.grid(True)

        # Success rate
        self.axes['success'] = ax3
        ax3.set_title('Success Rate (Moving Average)')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Success Rate (%)')
        ax3.grid(True)

        # Collision rate
        self.axes['collision'] = ax4
        ax4.set_title('Collision Rate (Moving Average)')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Collision Rate (%)')
        ax4.grid(True)

        # Initialize lines
        self.lines['rewards'], = ax1.plot([], [], 'b-', alpha=0.3)
        self.lines['rewards_ma'], = ax1.plot([], [], 'r-', linewidth=2)
        self.lines['lengths'], = ax2.plot([], [], 'g-')
        self.lines['success'], = ax3.plot([], [], 'b-', linewidth=2)
        self.lines['collision'], = ax4.plot([], [], 'r-', linewidth=2)

        plt.tight_layout()

    def update(self, episode_reward, episode_length, success, collision):
        """
        Update performance metrics

        Args:
            episode_reward: Total reward for the episode
            episode_length: Number of steps in the episode
            success: Whether the episode was successful
            collision: Whether a collision occurred
        """
        self.episode_rewards.append(episode_reward)
        self.episode_lengths.append(episode_length)
        self.success_rates.append(1.0 if success else 0.0)
        self.collision_rates.append(1.0 if collision else 0.0)

        # Update plots
        episodes = np.arange(len(self.episode_rewards))

        # Rewards
        self.lines['rewards'].set_data(episodes, self.episode_rewards)
        if len(self.episode_rewards) >= self.window_size:
            ma = np.convolve(self.episode_rewards,
                           np.ones(self.window_size)/self.window_size,
                           mode='valid')
            ma_episodes = episodes[self.window_size-1:]
            self.lines['rewards_ma'].set_data(ma_episodes, ma)

        # Lengths
        self.lines['lengths'].set_data(episodes, self.episode_lengths)

        # Success rate
        if len(self.success_rates) > 0:
            success_ma = np.array(self.success_rates).mean() * 100
            success_episodes = episodes[-len(self.success_rates):]
            success_values = np.cumsum(self.success_rates) / np.arange(1, len(self.success_rates)+1) * 100
            self.lines['success'].set_data(success_episodes, success_values)

        # Collision rate
        if len(self.collision_rates) > 0:
            collision_ma = np.array(self.collision_rates).mean() * 100
            collision_episodes = episodes[-len(self.collision_rates):]
            collision_values = np.cumsum(self.collision_rates) / np.arange(1, len(self.collision_rates)+1) * 100
            self.lines['collision'].set_data(collision_episodes, collision_values)

        # Update axis limits
        for ax in self.axes.values():
            ax.relim()
            ax.autoscale_view()

        self.fig.canvas.draw_idle()


def create_realtime_visualizer(env):
    """
    Create and return a real-time visualizer for the environment

    Args:
        env: Gym-Ocean environment instance

    Returns:
        RealtimeVisualizer: Configured visualizer instance
    """
    visualizer = RealtimeVisualizer(env)
    return visualizer
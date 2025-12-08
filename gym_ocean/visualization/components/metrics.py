"""
Metrics visualization panel.

Displays real-time metrics and statistics during simulation:
- Position/velocity plots
- Reward tracking
- Task-specific metrics
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt


class MetricsPanel:
    """
    Displays metrics and statistics in visualization.

    Features:
    - Time-series plots for position, velocity, etc.
    - Reward/cost tracking
    - Custom metrics display
    """

    DEFAULT_CONFIG = {
        'position_color': '#3b82f6',    # Blue
        'velocity_color': '#22c55e',    # Green
        'reward_color': '#f59e0b',      # Orange
        'cost_color': '#ef4444',        # Red
        'line_width': 1.5,
        'grid_alpha': 0.3,
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize metrics panel.

        Args:
            config: Configuration dictionary
        """
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}

        # History buffers
        self.time_history: List[float] = []
        self.position_history: List[np.ndarray] = []
        self.velocity_history: List[np.ndarray] = []
        self.reward_history: List[float] = []
        self.cost_history: List[float] = []
        self.custom_metrics: Dict[str, List[float]] = {}

    def reset(self) -> None:
        """Reset all history buffers."""
        self.time_history.clear()
        self.position_history.clear()
        self.velocity_history.clear()
        self.reward_history.clear()
        self.cost_history.clear()
        self.custom_metrics.clear()

    def update(
        self,
        time: float,
        position: Optional[np.ndarray] = None,
        velocity: Optional[np.ndarray] = None,
        reward: Optional[float] = None,
        cost: Optional[float] = None,
        **kwargs
    ) -> None:
        """
        Update metrics history.

        Args:
            time: Current simulation time
            position: Vehicle position [x, y, z]
            velocity: Vehicle velocity
            reward: Step reward
            cost: Step cost
            **kwargs: Additional custom metrics
        """
        self.time_history.append(time)

        if position is not None:
            self.position_history.append(position.copy())
        if velocity is not None:
            self.velocity_history.append(velocity.copy())
        if reward is not None:
            self.reward_history.append(reward)
        if cost is not None:
            self.cost_history.append(cost)

        # Custom metrics
        for key, value in kwargs.items():
            if key not in self.custom_metrics:
                self.custom_metrics[key] = []
            self.custom_metrics[key].append(value)

    def draw_position(self, ax: plt.Axes, component: str = 'all') -> None:
        """
        Draw position time series.

        Args:
            ax: Matplotlib axis
            component: 'x', 'y', 'z', or 'all'
        """
        if not self.position_history:
            return

        times = np.array(self.time_history)
        positions = np.array(self.position_history)

        components = {
            'x': (0, 'r-', 'X'),
            'y': (1, 'g-', 'Y'),
            'z': (2, 'b-', 'Z'),
        }

        if component == 'all':
            for comp, (idx, style, label) in components.items():
                ax.plot(
                    times, positions[:, idx],
                    style, linewidth=self.config['line_width'],
                    label=f'{label} position', alpha=0.8
                )
        elif component in components:
            idx, style, label = components[component]
            ax.plot(
                times, positions[:, idx],
                style, linewidth=self.config['line_width'],
                label=f'{label} position'
            )

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Position [m]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=self.config['grid_alpha'])

    def draw_velocity(self, ax: plt.Axes, component: str = 'magnitude') -> None:
        """
        Draw velocity time series.

        Args:
            ax: Matplotlib axis
            component: 'x', 'y', 'z', 'magnitude', or 'all'
        """
        if not self.velocity_history:
            return

        times = np.array(self.time_history)
        velocities = np.array(self.velocity_history)

        if component == 'magnitude':
            magnitudes = np.linalg.norm(velocities, axis=1)
            ax.plot(
                times, magnitudes,
                color=self.config['velocity_color'],
                linewidth=self.config['line_width'],
                label='Speed'
            )
        elif component == 'all':
            ax.plot(times, velocities[:, 0], 'r-', label='Vx', alpha=0.8)
            ax.plot(times, velocities[:, 1], 'g-', label='Vy', alpha=0.8)
            ax.plot(times, velocities[:, 2], 'b-', label='Vz', alpha=0.8)
        else:
            idx = {'x': 0, 'y': 1, 'z': 2}.get(component, 0)
            ax.plot(
                times, velocities[:, idx],
                color=self.config['velocity_color'],
                linewidth=self.config['line_width'],
                label=f'V{component}'
            )

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Velocity [m/s]')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=self.config['grid_alpha'])

    def draw_rewards(self, ax: plt.Axes, show_cumulative: bool = True) -> None:
        """
        Draw reward time series.

        Args:
            ax: Matplotlib axis
            show_cumulative: Whether to show cumulative reward
        """
        if not self.reward_history:
            return

        times = np.array(self.time_history[:len(self.reward_history)])
        rewards = np.array(self.reward_history)

        ax.plot(
            times, rewards,
            color=self.config['reward_color'],
            linewidth=self.config['line_width'],
            alpha=0.7,
            label='Step Reward'
        )

        if show_cumulative:
            ax2 = ax.twinx()
            cumulative = np.cumsum(rewards)
            ax2.plot(
                times, cumulative,
                color=self.config['reward_color'],
                linewidth=self.config['line_width'],
                linestyle='--',
                label='Cumulative'
            )
            ax2.set_ylabel('Cumulative Reward')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Step Reward')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=self.config['grid_alpha'])

    def draw_costs(self, ax: plt.Axes, show_cumulative: bool = True) -> None:
        """
        Draw cost time series.

        Args:
            ax: Matplotlib axis
            show_cumulative: Whether to show cumulative cost
        """
        if not self.cost_history:
            return

        times = np.array(self.time_history[:len(self.cost_history)])
        costs = np.array(self.cost_history)

        ax.plot(
            times, costs,
            color=self.config['cost_color'],
            linewidth=self.config['line_width'],
            alpha=0.7,
            label='Step Cost'
        )

        if show_cumulative:
            ax2 = ax.twinx()
            cumulative = np.cumsum(costs)
            ax2.plot(
                times, cumulative,
                color=self.config['cost_color'],
                linewidth=self.config['line_width'],
                linestyle='--',
                label='Cumulative'
            )
            ax2.set_ylabel('Cumulative Cost')

        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Step Cost')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=self.config['grid_alpha'])

    def draw_custom_metric(
        self,
        ax: plt.Axes,
        metric_name: str,
        color: Optional[str] = None,
        label: Optional[str] = None
    ) -> None:
        """
        Draw custom metric time series.

        Args:
            ax: Matplotlib axis
            metric_name: Name of the metric in custom_metrics
            color: Line color
            label: Legend label
        """
        if metric_name not in self.custom_metrics:
            return

        times = np.array(self.time_history[:len(self.custom_metrics[metric_name])])
        values = np.array(self.custom_metrics[metric_name])

        ax.plot(
            times, values,
            color=color or '#6366f1',
            linewidth=self.config['line_width'],
            label=label or metric_name
        )

        ax.set_xlabel('Time [s]')
        ax.set_ylabel(label or metric_name)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=self.config['grid_alpha'])

    def draw_summary_text(self, ax: plt.Axes) -> None:
        """
        Draw summary statistics as text.

        Args:
            ax: Matplotlib axis
        """
        ax.axis('off')

        lines = ["Simulation Summary", "=" * 25]

        if self.time_history:
            lines.append(f"Duration: {self.time_history[-1]:.1f} s")
            lines.append(f"Steps: {len(self.time_history)}")

        if self.position_history:
            positions = np.array(self.position_history)
            total_distance = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
            lines.append(f"Distance: {total_distance:.1f} m")

        if self.velocity_history:
            velocities = np.array(self.velocity_history)
            avg_speed = np.mean(np.linalg.norm(velocities, axis=1))
            max_speed = np.max(np.linalg.norm(velocities, axis=1))
            lines.append(f"Avg Speed: {avg_speed:.2f} m/s")
            lines.append(f"Max Speed: {max_speed:.2f} m/s")

        if self.reward_history:
            total_reward = sum(self.reward_history)
            avg_reward = np.mean(self.reward_history)
            lines.append("-" * 25)
            lines.append(f"Total Reward: {total_reward:.2f}")
            lines.append(f"Avg Reward: {avg_reward:.4f}")

        if self.cost_history:
            total_cost = sum(self.cost_history)
            lines.append(f"Total Cost: {total_cost:.2f}")

        text = "\n".join(lines)
        ax.text(
            0.05, 0.95, text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    def get_history(self) -> Dict[str, np.ndarray]:
        """
        Get all history as dictionary of arrays.

        Returns:
            Dictionary with time, position, velocity, reward, cost arrays
        """
        history = {
            'time': np.array(self.time_history),
        }

        if self.position_history:
            history['position'] = np.array(self.position_history)
        if self.velocity_history:
            history['velocity'] = np.array(self.velocity_history)
        if self.reward_history:
            history['reward'] = np.array(self.reward_history)
        if self.cost_history:
            history['cost'] = np.array(self.cost_history)

        for key, values in self.custom_metrics.items():
            history[key] = np.array(values)

        return history

"""
状态与控制信号图表绘制模块。

从 matplotlib_renderer.py 拆分，提供强化学习训练和评估过程中的状态曲线绘制能力。
包含：状态历史、控制指令历史、误差历史、以及整体运行摘要面板。
"""

from typing import Dict, Optional, Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..config import VisualizationConfig


def plot_state_history(data: Dict, config: Optional[VisualizationConfig] = None) -> Figure:
    """绘制状态历史。"""
    config = config or VisualizationConfig()
    colors = config.colors

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    time = data['time']

    # Position
    ax = axes[0]
    ax.plot(time, data['position'][:, 0], label='N', color=colors['trajectory'])
    ax.plot(time, data['position'][:, 1], label='E', color=colors['history'])
    ax.plot(time, data['position'][:, 2], label='D', color=colors['desired'])
    ax.set_ylabel('Position [m]')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # Attitude
    ax = axes[1]
    ax.plot(time, np.rad2deg(data['attitude'][:, 0]), label='Roll', color=colors['trajectory'])
    ax.plot(time, np.rad2deg(data['attitude'][:, 1]), label='Pitch', color=colors['history'])
    ax.plot(time, np.rad2deg(data['attitude'][:, 2]), label='Yaw', color=colors['desired'])
    ax.set_ylabel('Attitude [deg]')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # Velocity
    ax = axes[2]
    ax.plot(time, data['velocity'][:, 0], label='u', color=colors['trajectory'])
    ax.plot(time, data['velocity'][:, 1], label='v', color=colors['history'])
    ax.plot(time, data['velocity'][:, 2], label='w', color=colors['desired'])
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [m/s]')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle('AUV State History', y=0.95)
    fig.tight_layout()
    return fig


def plot_control_history(data: Dict, config: Optional[VisualizationConfig] = None) -> Figure:
    """绘制控制历史。"""
    config = config or VisualizationConfig()
    colors = config.colors

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    time = data['time']
    actions = np.asarray(data['action'])
    if actions.ndim == 1:
        actions = actions.reshape(-1, 1)

    # 计算有效时间步
    n_steps = min(len(time), len(actions))
    time_plot = time[:n_steps]
    actions_plot = actions[:n_steps]

    ax = axes[0]
    for i in range(min(3, actions.shape[1])):
        ax.plot(time_plot, actions_plot[:, i], label=f'Ctrl {i}', color=list(colors.values())[i % len(colors)])
    ax.set_ylabel('Control Inputs')
    if ax.has_data():
        ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if actions.shape[1] > 3:
        for i in range(3, actions.shape[1]):
            ax.plot(time_plot, actions_plot[:, i], label=f'Ctrl {i}', color=list(colors.values())[i % len(colors)])
    else:
        ax.text(
            0.5, 0.5, 'No auxiliary inputs',
            transform=ax.transAxes,
            ha='center',
            va='center',
            color='gray',
            fontsize=10,
        )
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Aux Inputs')
    if ax.has_data():
        ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle('Control Signal History', y=0.95)
    fig.tight_layout()
    return fig


def plot_error_history(data: Dict, task_visualizer: Any = None, config: Optional[VisualizationConfig] = None) -> Figure:
    """绘制任务误差历史。"""
    if task_visualizer and hasattr(task_visualizer, 'plot_error_history'):
        return task_visualizer.plot_error_history(data, config)

    config = config or VisualizationConfig()
    time = data['time']
    errors = data.get('errors', np.zeros((len(time), 3)))

    if task_visualizer is not None:
        labels = task_visualizer.get_error_labels()
    else:
        labels = ['Error 1', 'Error 2', 'Error 3']

    has_real_data = np.any(np.abs(errors) > 1e-9)

    if not has_real_data:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(
            0.5, 0.5, 'No error data collected\n(task visualizer may not be registered)',
            ha='center', va='center', transform=ax.transAxes, fontsize=11, color='gray',
        )
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Error')
        ax.grid(True, alpha=0.3)
        return fig

    n_errors = errors.shape[1] if errors.ndim == 2 else 1
    fig, axes = plt.subplots(n_errors, 1, figsize=(10, 3 * n_errors), sharex=True)
    if n_errors == 1:
        axes = [axes]

    err_colors = ['#dc2626', '#2563eb', '#16a34a', '#f59e0b', '#8b5cf6']
    for i in range(n_errors):
        ax = axes[i]
        lbl = labels[i] if i < len(labels) else f'Error {i}'
        ax.plot(time, errors[:, i], color=err_colors[i % len(err_colors)], linewidth=1.2, label=lbl)
        ax.set_ylabel(lbl)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time [s]')
    fig.suptitle('Error History', y=0.95)
    fig.tight_layout()

    if task_visualizer is not None:
        task_visualizer.customize_error_plot(axes, data)

    return fig


def plot_summary(
    data: Dict,
    task_visualizer: Any = None,
    termination_reason: str = None,
    termination_details: Dict = None,
    is_success: bool = None,
    config: Optional[VisualizationConfig] = None,
) -> Figure:
    """绘制综合摘要图表面板。"""
    if task_visualizer and hasattr(task_visualizer, 'plot_summary'):
        return task_visualizer.plot_summary(
            data,
            termination_reason=termination_reason,
            termination_details=termination_details,
            is_success=is_success
        )

    config = config or VisualizationConfig()
    time = data['time']
    n_steps = len(time)
    cum_reward = data.get('cumulative_reward', np.zeros(n_steps))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 左上: Episode 信息
    ax = axes[0, 0]
    ax.axis('off')
    status_mark = 'SUCCESS' if is_success else 'FAIL'
    status_color = '#22c55e' if is_success else '#ef4444'
    info_text = (
        f"Task: {data.get('task_name', 'unknown')}\n"
        f"Steps: {n_steps}\n"
        f"Duration: {time[-1]:.1f} s\n"
        f"Termination: {termination_reason or 'N/A'}\n"
        f"Status: {status_mark}"
    )
    if task_visualizer is not None:
        stats = task_visualizer.get_summary_stats(data)
        for k, v in stats.items():
            info_text += f"\n{k}: {v:.3f}" if isinstance(v, float) else f"\n{k}: {v}"

    ax.text(
        0.1, 0.9, info_text,
        transform=ax.transAxes, fontsize=11, verticalalignment='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f4ff', alpha=0.9),
    )
    ax.text(
        0.7, 0.15, status_mark, transform=ax.transAxes,
        fontsize=22, fontweight='bold', color=status_color,
        ha='center', va='center',
    )
    ax.set_title('Episode Info')

    # 右上: 累积奖励曲线
    ax = axes[0, 1]
    if len(cum_reward) > 0 and np.any(cum_reward != 0):
        ax.plot(time[:len(cum_reward)], cum_reward, color='#2563eb', linewidth=1.5)
        ax.fill_between(time[:len(cum_reward)], 0, cum_reward, alpha=0.15, color='#2563eb')
        ax.axhline(y=0, color='gray', linewidth=0.5, linestyle='--')
        ax.set_ylabel('Cumulative Reward')
    else:
        ax.text(0.5, 0.5, 'No reward data', ha='center', va='center',
                transform=ax.transAxes, color='gray')
    ax.set_xlabel('Time [s]')
    ax.set_title('Reward Curve')
    ax.grid(True, alpha=0.3)

    # 左下: 速度模量
    ax = axes[1, 0]
    vel = data.get('velocity', np.zeros((n_steps, 3)))
    speed = np.linalg.norm(vel, axis=1)
    ax.plot(time[:len(speed)], speed, color='#f59e0b', linewidth=1.2)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Speed [m/s]')
    ax.set_title('Speed Profile')
    ax.grid(True, alpha=0.3)

    # 右下: 位置 3D 散点（俯视）
    ax = axes[1, 1]
    pos = data.get('position', np.zeros((n_steps, 3)))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=time[:len(pos)], cmap='viridis', s=3, alpha=0.7)
    ax.scatter(pos[0, 0], pos[0, 1], color='#22c55e', s=80, marker='o',
               edgecolors='white', linewidths=1.5, zorder=5, label='Start')
    ax.scatter(pos[-1, 0], pos[-1, 1], color=status_color, s=80, marker='s',
               edgecolors='white', linewidths=1.5, zorder=5, label='End')
    ax.set_xlabel('North [m]')
    ax.set_ylabel('East [m]')
    ax.set_title('XY Trajectory (color = time)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.colorbar(sc, ax=ax, label='Time [s]', shrink=0.8)

    fig.suptitle('Episode Summary', fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout()
    return fig

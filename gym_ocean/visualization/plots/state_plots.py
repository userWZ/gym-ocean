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
    actions = data['action']

    # 计算有效时间步
    n_steps = min(len(time), len(actions))
    time_plot = time[:n_steps]
    actions_plot = actions[:n_steps]

    ax = axes[0]
    for i in range(min(3, actions.shape[1])):
        ax.plot(time_plot, actions_plot[:, i], label=f'Ctrl {i}', color=list(colors.values())[i % len(colors)])
    ax.set_ylabel('Control Inputs')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if actions.shape[1] > 3:
        for i in range(3, actions.shape[1]):
            ax.plot(time_plot, actions_plot[:, i], label=f'Ctrl {i}', color=list(colors.values())[i % len(colors)])
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Aux Inputs')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle('Control Signal History', y=0.95)
    fig.tight_layout()
    return fig


def plot_error_history(data: Dict, task_visualizer: Any = None, config: Optional[VisualizationConfig] = None) -> Figure:
    """绘制任务误差历史。"""
    if task_visualizer and hasattr(task_visualizer, 'plot_error_history'):
        return task_visualizer.plot_error_history(data, config)

    # 保底绘制（如果不符合要求或为空）
    fig, ax = plt.subplots(figsize=(10, 4))
    time = data['time']
    # 如果找不到误差数据，画空图
    ax.plot(time, np.zeros_like(time), label='Default Error', color='gray')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Error')
    ax.legend()
    ax.grid(True)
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

    # 简易默认 Summary
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    # 可以将之前的 state, control 等按坐标轴画，但简化期间，我们仅文字提示。
    ax = axes[0, 0]
    ax.text(0.5, 0.5, f"Steps: {len(data['time'])}\nStatus: {termination_reason}\nSuccess: {is_success}",
            ha='center', va='center', fontsize=12)
    ax.axis('off')
    
    fig.suptitle('Episode Summary', y=0.95)
    fig.tight_layout()
    return fig

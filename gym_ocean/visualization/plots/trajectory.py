"""
3D 轨迹绘图模块。

提供 AUV 在 3D 空间中的运行轨迹可视化对比。
"""

from typing import Dict, Optional, Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..config import VisualizationConfig


def plot_trajectory_3d(
    data: Dict,
    task_visualizer: Any = None,
    config: Optional[VisualizationConfig] = None,
) -> Figure:
    """
    绘制 3D 轨迹对比图。

    如果 task_visualizer 提供了 plot_trajectory_3d，则优先使用它。
    否则使用默认绘制，并调用 customize_trajectory_plot 叠加任务元素。
    """
    if task_visualizer and hasattr(task_visualizer, 'plot_trajectory_3d'):
        return task_visualizer.plot_trajectory_3d(data, config)

    config = config or VisualizationConfig()
    colors = config.colors

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    pos = data['position']

    ax.plot(
        pos[:, 0], pos[:, 1], pos[:, 2],
        label='Actual Trajectory',
        color=colors.get('trajectory', 'blue'),
        linewidth=2,
    )

    ax.scatter(
        pos[0, 0], pos[0, 1], pos[0, 2],
        color=colors.get('start', 'green'),
        s=100, marker='o', label='Start',
    )
    ax.scatter(
        pos[-1, 0], pos[-1, 1], pos[-1, 2],
        color=colors.get('goal', 'red'),
        s=100, marker='x', label='End',
    )

    if task_visualizer is not None:
        task_visualizer.customize_trajectory_plot(ax, data, colors)

    ax.set_xlabel('North [m]')
    ax.set_ylabel('East [m]')
    ax.set_zlabel('Depth [m]')
    ax.legend()

    frame_points = [pos]
    path_waypoints = data.get('path_waypoints')
    if path_waypoints is not None:
        path_waypoints = np.asarray(path_waypoints)
        if path_waypoints.ndim == 2 and path_waypoints.shape[1] >= 3:
            finite_waypoints = path_waypoints[:, :3][np.isfinite(path_waypoints[:, :3]).all(axis=1)]
            if len(finite_waypoints) > 0:
                frame_points.append(finite_waypoints)

    frame_points = np.vstack(frame_points)
    max_range = max(
        np.ptp(frame_points[:, 0]),
        np.ptp(frame_points[:, 1]),
        np.ptp(frame_points[:, 2]),
        1.0,
    ) / 2.0 * 1.1
    mid = (frame_points.min(axis=0) + frame_points.max(axis=0)) / 2.0

    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    fig.tight_layout()
    return fig

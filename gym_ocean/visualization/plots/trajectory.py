"""
3D 轨迹绘图模块。

提供 AUV 在 3D 空间中的运行轨迹可视化对比。
"""

from typing import Dict, Optional, Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..config import VisualizationConfig


def plot_trajectory_3d(data: Dict, task_visualizer: Any = None, config: Optional[VisualizationConfig] = None) -> Figure:
    """
    绘制 3D 轨迹对比图。
    
    如果 task_visualizer 提供了 plot_trajectory_3d，则优先使用它。
    """
    if task_visualizer and hasattr(task_visualizer, 'plot_trajectory_3d'):
        return task_visualizer.plot_trajectory_3d(data, config)

    # 默认基本绘制
    config = config or VisualizationConfig()
    colors = config.colors

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    pos = data['position']
    
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 
            label='Actual Trajectory', 
            color=colors.get('trajectory', 'blue'), 
            linewidth=2)

    ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], 
               color=colors.get('start', 'green'), 
               s=100, marker='o', label='Start')
    ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], 
               color=colors.get('end', 'red'), 
               s=100, marker='x', label='End')

    ax.set_xlabel('North [m]')
    ax.set_ylabel('East [m]')
    ax.set_zlabel('Depth [m]')
    ax.legend()
    
    # 获取合理的绘制域
    max_range = np.array([
        pos[:, 0].max() - pos[:, 0].min(),
        pos[:, 1].max() - pos[:, 1].min(),
        pos[:, 2].max() - pos[:, 2].min()
    ]).max() / 2.0

    mid_x = (pos[:, 0].max() + pos[:, 0].min()) * 0.5
    mid_y = (pos[:, 1].max() + pos[:, 1].min()) * 0.5
    mid_z = (pos[:, 2].max() + pos[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    fig.tight_layout()
    return fig

# 防止未导入 numpy 出错
import numpy as np

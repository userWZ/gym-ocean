"""
航点导航任务可视化器。
"""

from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

from .base import TaskVisualizer
from . import register

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D


@register('waypoint_nav')
class WaypointNavVisualizer(TaskVisualizer):
    """航点导航任务可视化器。"""

    @property
    def task_name(self) -> str:
        return 'waypoint_nav'

    def _get_waypoints(self, env) -> Optional[np.ndarray]:
        wps = getattr(env, 'waypoints', None)
        if wps is None or len(wps) == 0:
            wps = getattr(env, '_waypoints', None)
        if wps is None or len(wps) == 0:
            return None
        return np.asarray(wps)

    def draw_3d_elements(self, ax: 'Axes3D', env, colors: Dict[str, str]) -> None:
        wps = self._get_waypoints(env)
        if wps is None:
            return
        color = colors.get('path', '#16a34a')
        ax.scatter3D(
            wps[:, 0], wps[:, 1], wps[:, 2],
            color=color, s=60, marker='^', alpha=0.8,
            edgecolors='white', label='Waypoints',
        )
        ax.plot3D(
            wps[:, 0], wps[:, 1], wps[:, 2],
            color=color, linestyle=':', linewidth=1, alpha=0.5,
        )

    def draw_2d_elements(self, ax: 'Axes', env, colors: Dict[str, str], view: str = 'xy') -> None:
        wps = self._get_waypoints(env)
        if wps is None:
            return
        color = colors.get('path', '#16a34a')
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        ax.scatter(wps[:, i1], wps[:, i2], color=color, s=60, marker='^', alpha=0.8)
        ax.plot(wps[:, i1], wps[:, i2], color=color, linestyle=':', linewidth=1, alpha=0.5)

    def get_info_lines(self, env) -> List[str]:
        wps = self._get_waypoints(env)
        idx = getattr(env, '_current_wp_idx', 0)
        n_wps = 0 if wps is None else len(wps)
        return [
            f'Waypoints: {n_wps}',
            f'Current WP: {idx}/{n_wps}',
        ]

    def get_error_data(self, env) -> List[float]:
        pos = env.vehicle.position if hasattr(env, 'vehicle') and env.vehicle else np.zeros(3)
        wps = self._get_waypoints(env)
        idx = getattr(env, '_current_wp_idx', 0)
        if wps is not None and idx < len(wps):
            target = np.asarray(wps[idx])
            dist = float(np.linalg.norm(pos - target))
            hdg_err = float(np.arctan2(target[1] - pos[1], target[0] - pos[0]) - env.vehicle.attitude[2]) if hasattr(env, 'vehicle') and env.vehicle else 0.0
            return [dist, hdg_err, 0.0]
        return [0.0, 0.0, 0.0]

    def get_error_labels(self) -> List[str]:
        return ['Distance to WP [m]', 'Heading Error [rad]', 'Reserved']

    def collect_step_data(self, env, action: np.ndarray) -> Dict[str, Any]:
        wps = self._get_waypoints(env)
        idx = getattr(env, '_current_wp_idx', 0)
        return {
            'current_wp_idx': idx,
            'total_wps': 0 if wps is None else len(wps),
        }

    def customize_trajectory_plot(self, ax: 'Axes3D', data: Dict[str, Any], colors: Dict[str, str]) -> None:
        task_data = data.get('task_data', [])
        if not task_data:
            return
        path_wps = data.get('path_waypoints')
        if path_wps is not None and len(path_wps) > 0:
            wps = np.asarray(path_wps)
            color = colors.get('path', '#16a34a')
            ax.scatter3D(
                wps[:, 0], wps[:, 1], wps[:, 2],
                color=color, s=80, marker='^',
                edgecolors='white', linewidths=1.5,
                label='Waypoints',
            )
            ax.plot3D(
                wps[:, 0], wps[:, 1], wps[:, 2],
                color=color, linestyle=':', linewidth=1, alpha=0.5,
            )

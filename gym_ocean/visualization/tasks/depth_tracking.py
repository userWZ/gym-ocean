"""
深度跟踪任务可视化器。
"""

from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

from .base import TaskVisualizer
from . import register

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D


@register('depth_tracking')
class DepthTrackingVisualizer(TaskVisualizer):
    """深度跟踪任务可视化器。"""

    @property
    def task_name(self) -> str:
        return 'depth_tracking'

    def draw_3d_elements(self, ax: 'Axes3D', env, colors: Dict[str, str]) -> None:
        target_z = getattr(env, '_target_depth', None)
        if target_z is None:
            return
        from ..utils import resolve_bounds
        bounds = resolve_bounds(env)
        x_range = bounds['x']
        y_range = bounds['y']
        ax.plot3D(
            [x_range[0], x_range[1]], [0, 0], [target_z, target_z],
            color=colors.get('target', '#FF6600'), linestyle='--', linewidth=2,
            alpha=0.7, label=f'Target z={target_z:.1f}m',
        )

    def draw_2d_elements(self, ax: 'Axes', env, colors: Dict[str, str], view: str = 'xy') -> None:
        if view != 'xz':
            return
        target_z = getattr(env, '_target_depth', None)
        if target_z is None:
            return
        ax.axhline(
            y=target_z, color=colors.get('target', '#FF6600'),
            linestyle='--', linewidth=2, alpha=0.7,
            label=f'Target z={target_z:.1f}m',
        )
        ax.legend(loc='lower right', fontsize=8)

    def get_info_lines(self, env) -> List[str]:
        lines = []
        target_z = getattr(env, '_target_depth', None)
        if target_z is not None:
            lines.append(f'Target Depth: {target_z:.1f} m')
        max_err = getattr(env, '_max_depth_error', None)
        if max_err is not None:
            lines.append(f'Max Depth Error: {max_err:.1f} m')
        profile = 'constant'
        if hasattr(env, '_depth_profile'):
            profile = getattr(env, '_depth_profile', 'constant')
        lines.append(f'Profile: {profile}')
        return lines

    def get_error_data(self, env) -> List[float]:
        if not hasattr(env, 'vehicle') or env.vehicle is None:
            return [0.0, 0.0, 0.0]
        current_z = float(env.vehicle.position[2])
        target_z = getattr(env, '_target_depth', current_z)
        depth_err = current_z - target_z
        pitch = float(env.vehicle.attitude[1])
        speed = float(np.linalg.norm(env.vehicle.relative_velocity[:3]))
        return [depth_err, pitch, speed]

    def get_error_labels(self) -> List[str]:
        return ['Depth Error [m]', 'Pitch [rad]', 'Speed [m/s]']

    def collect_step_data(self, env, action: np.ndarray) -> Dict[str, Any]:
        target_z = getattr(env, '_target_depth', 0.0)
        current_z = float(env.vehicle.position[2]) if hasattr(env, 'vehicle') and env.vehicle else 0.0
        return {
            'target_depth': target_z,
            'current_depth': current_z,
            'depth_error': current_z - target_z,
        }

    def get_custom_plot_names(self) -> List[str]:
        return ['depth_profile']

    def plot_custom_figure(self, name: str, data: Dict[str, Any], save_path: Optional[str] = None):
        if name != 'depth_profile':
            return super().plot_custom_figure(name, data, save_path)

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        time = data['time']
        task_data = data.get('task_data', [])

        targets = [d.get('target_depth', 0) for d in task_data]
        currents = [d.get('current_depth', 0) for d in task_data]

        n = min(len(time), len(targets))
        ax.plot(time[:n], currents[:n], color='#2563eb', linewidth=1.5, label='Actual Depth')
        ax.plot(time[:n], targets[:n], color='#ef4444', linestyle='--', linewidth=1.5, label='Target Depth')
        ax.fill_between(
            time[:n],
            [t - 1.0 for t in targets[:n]],
            [t + 1.0 for t in targets[:n]],
            alpha=0.1, color='#ef4444', label='±1m band',
        )
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Depth [m]')
        ax.set_title('Depth Tracking Profile')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig

    def customize_trajectory_plot(self, ax: 'Axes3D', data: Dict[str, Any], colors: Dict[str, str]) -> None:
        task_data = data.get('task_data', [])
        if not task_data:
            return
        target_z = task_data[0].get('target_depth')
        if target_z is None:
            return
        pos = data['position']
        x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
        y_mid = pos[:, 1].mean()
        ax.plot3D(
            [x_min, x_max], [y_mid, y_mid], [target_z, target_z],
            color=colors.get('target', '#FF6600'), linestyle='--', linewidth=2,
            alpha=0.7, label=f'Target z={target_z:.1f}m',
        )

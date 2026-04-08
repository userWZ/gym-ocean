"""
路径跟踪任务可视化器。

负责 PathFollowingEnv 和 TerrainFollowingEnv 通用的路径可视化。
"""

from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

from .base import TaskVisualizer
from . import register

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D

    try:
        import pyvista as pv
    except ImportError:
        pv = None


@register('path_following')
class PathFollowingVisualizer(TaskVisualizer):
    """路径跟踪任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'path_following'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制路径和航点。"""
        path = getattr(env, 'path', None)
        if path is None:
            return
        
        color = colors.get('path', '#16a34a')
        
        # 绘制路径曲线
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, 200)
                pts = np.array([path(u_) for u_ in u])
                ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                         color=color, linestyle='--', linewidth=2, 
                         alpha=0.7, label='Path')
            except Exception:
                pass
        
        # 绘制航点
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            if len(wps) > 0:
                ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], 
                            color=color, s=50, marker='^', 
                            alpha=0.8, edgecolors='white',
                            label='Waypoints')
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制路径（2D 投影）。"""
        path = getattr(env, 'path', None)
        if path is None:
            return
        
        color = colors.get('path', '#16a34a')
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        # 绘制路径曲线
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, 200)
                pts = np.array([path(u_) for u_ in u])
                ax.plot(pts[:, i1], pts[:, i2], 
                       color=color, linestyle='--', linewidth=2, 
                       alpha=0.7, label='Path')
            except Exception:
                pass
        
        # 绘制航点
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            if len(wps) > 0:
                ax.scatter(wps[:, i1], wps[:, i2], 
                          color=color, s=50, marker='^', alpha=0.8)
    
    def get_info_lines(self, env) -> List[str]:
        """返回路径信息。"""
        lines = []
        path = getattr(env, 'path', None)
        if path is not None:
            if hasattr(path, 'length'):
                lines.append(f"Path Length: {path.length:.1f} m")
            if hasattr(path, 'waypoints'):
                lines.append(f"Waypoints: {len(path.waypoints)}")
        return lines
    
    def get_error_data(self, env) -> List[float]:
        """获取路径跟踪误差。"""
        tracker = getattr(env, 'tracker', None) or getattr(env, 'path_follower', None)
        if tracker is not None:
            return [
                getattr(tracker, 'cross_track_error', 0.0),
                getattr(tracker, 'heading_error', 0.0),
                getattr(tracker, 'pitch_error', 0.0),
            ]
        return [0.0, 0.0, 0.0]
    
    def get_error_labels(self) -> List[str]:
        """误差标签。"""
        return ['Cross-track [m]', 'Heading [rad]', 'Pitch [rad]']
    
    def customize_trajectory_plot(
        self, 
        ax: 'Axes3D', 
        data: Dict[str, Any],
        colors: Dict[str, str]
    ) -> None:
        """在轨迹图中绘制参考路径。"""
        reference_path = data.get('reference_path')
        path_waypoints = data.get('path_waypoints')
        
        color = colors.get('path', '#16a34a')
        
        # 绘制参考路径
        if reference_path is not None:
            if hasattr(reference_path, 'length') and hasattr(reference_path, '__call__'):
                try:
                    u = np.linspace(0, reference_path.length, 200)
                    pts = np.array([reference_path(u_) for u_ in u])
                    ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                             color=color, linestyle='--', linewidth=2.5, 
                             alpha=0.8, label='Reference')
                except Exception:
                    pass
        
        # 绘制航点
        if path_waypoints is not None and len(path_waypoints) > 0:
            wps = np.asarray(path_waypoints)
            ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], 
                        color=color, s=80, marker='^', 
                        edgecolors='white', linewidths=1.5, 
                        label='Waypoints')
    
    def customize_error_plot(
        self, 
        axes: List['Axes'], 
        data: Dict[str, Any]
    ) -> None:
        """自定义误差图表标签。"""
        if len(axes) >= 2:
            axes[0].set_ylabel('Cross-track [m]')
            axes[1].set_ylabel('Error [deg]')
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算路径跟踪统计。"""
        errors = data.get('errors', np.zeros((1, 3)))
        if len(errors) == 0:
            return {}

        return {
            'mean_cross_track_error': float(np.mean(np.abs(errors[:, 0]))),
            'max_cross_track_error': float(np.max(np.abs(errors[:, 0]))),
            'mean_heading_error_deg': float(np.rad2deg(np.mean(np.abs(errors[:, 1])))),
        }

    # =========================================================================
    # PyVista 3D 渲染
    # =========================================================================

    def add_pyvista_actors(
        self,
        plotter: 'pv.Plotter',
        env,
        colors: Dict[str, str]
    ) -> None:
        """在 PyVista 场景中添加路径和航点。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        path = getattr(env, 'path', None)
        if path is None:
            return

        color = colors.get('path', '#16a34a')

        # 绘制路径曲线
        if hasattr(path, 'waypoints') and len(path.waypoints) > 1:
            wp = np.asarray(path.waypoints)
            path_line = pv.Spline(wp, n_points=100)
            plotter.add_mesh(path_line, color=color, line_width=3, label='Path')

            # 航点标记
            wp_mesh = pv.PolyData(wp)
            plotter.add_mesh(wp_mesh, color='#228B22', point_size=8,
                           render_points_as_spheres=True, label='Waypoints')

    def get_pyvista_actor_names(self) -> List[str]:
        """返回此任务管理的 actor 名称。"""
        return ['path_line', 'waypoints']

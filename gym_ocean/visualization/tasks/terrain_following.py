"""
地形跟踪任务可视化器。

负责 TerrainFollowingEnv 的可视化：地形轮廓、离地高度、间隙监控等。
"""

from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

from .base import TaskVisualizer
from . import register

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D


@register('terrain_following')
class TerrainFollowingVisualizer(TaskVisualizer):
    """地形跟踪任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'terrain_following'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制路径和离地高度指示。"""
        path = getattr(env, 'path', None)
        terrain = getattr(env, 'terrain', None)
        
        if path is None:
            return
        
        color = colors.get('path', '#16a34a')
        
        # 绘制路径（与 PathFollowing 相同）
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, 200)
                pts = np.array([path(u_) for u_ in u])
                ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                         color=color, linestyle='--', linewidth=2, 
                         alpha=0.7, label='Path')
                
                # 在地形上绘制投影（如果有地形）
                if terrain is not None:
                    terrain_z = np.array([terrain.get_seafloor_z(p[0], p[1]) for p in pts])
                    ax.plot3D(pts[:, 0], pts[:, 1], terrain_z, 
                             color='#8B4513', linestyle='-', linewidth=1.5, 
                             alpha=0.5, label='Terrain Profile')
                    
                    # 绘制离地高度指示线（每隔一段距离）
                    for i in range(0, len(pts), len(pts) // 10):
                        ax.plot3D([pts[i, 0], pts[i, 0]], 
                                 [pts[i, 1], pts[i, 1]], 
                                 [terrain_z[i], pts[i, 2]], 
                                 color='orange', linewidth=1, alpha=0.6)
            except Exception:
                pass
        
        # 绘制航点
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            if len(wps) > 0:
                ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], 
                            color=color, s=50, marker='^', 
                            alpha=0.8, edgecolors='white')
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制路径和地形轮廓。"""
        path = getattr(env, 'path', None)
        if path is None:
            return
        
        color = colors.get('path', '#16a34a')
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        # 绘制路径
        if hasattr(path, 'length') and hasattr(path, '__call__'):
            try:
                u = np.linspace(0, path.length, 200)
                pts = np.array([path(u_) for u_ in u])
                ax.plot(pts[:, i1], pts[:, i2], 
                       color=color, linestyle='--', linewidth=2, 
                       alpha=0.7, label='Path')
                
                # XZ 视图：显示地形轮廓
                if view == 'xz':
                    terrain = getattr(env, 'terrain', None)
                    if terrain is not None:
                        terrain_z = np.array([terrain.get_seafloor_z(p[0], p[1]) for p in pts])
                        ax.fill_between(pts[:, 0], terrain_z, 
                                        min(terrain_z) - 5, 
                                        color='#8B4513', alpha=0.4, label='Terrain')
            except Exception:
                pass
        
        # 绘制航点
        if hasattr(path, 'waypoints'):
            wps = np.asarray(path.waypoints)
            if len(wps) > 0:
                ax.scatter(wps[:, i1], wps[:, i2], 
                          color=color, s=50, marker='^', alpha=0.8)
    
    def get_info_lines(self, env) -> List[str]:
        """返回地形跟踪信息。"""
        lines = []
        path = getattr(env, 'path', None)
        if path is not None:
            if hasattr(path, 'length'):
                lines.append(f"Path Length: {path.length:.1f} m")
        
        # 目标离地高度
        clearance_range = getattr(env, '_clearance_range', None)
        if clearance_range is not None:
            lines.append(f"Target Clearance: {clearance_range[0]:.1f}-{clearance_range[1]:.1f} m")
        
        # 当前离地高度
        vehicle = getattr(env, 'vehicle', None)
        terrain = getattr(env, 'terrain', None)
        if vehicle is not None and terrain is not None:
            seafloor_z = terrain.get_seafloor_z(vehicle.position[0], vehicle.position[1])
            clearance = vehicle.position[2] - seafloor_z
            lines.append(f"Current Clearance: {clearance:.1f} m")
        
        return lines
    
    def collect_step_data(self, env, action: np.ndarray) -> Dict[str, Any]:
        """收集离地高度数据。"""
        vehicle = getattr(env, 'vehicle', None)
        terrain = getattr(env, 'terrain', None)
        
        if vehicle is None or terrain is None:
            return {'terrain_clearance': 0.0}
        
        seafloor_z = terrain.get_seafloor_z(vehicle.position[0], vehicle.position[1])
        clearance = vehicle.position[2] - seafloor_z
        
        return {
            'terrain_clearance': float(clearance),
            'seafloor_z': float(seafloor_z),
            'target_clearance': float(getattr(env, '_target_clearance', 5.0)),
        }
    
    def get_error_data(self, env) -> List[float]:
        """获取地形跟踪误差。"""
        # 路径跟踪误差
        path_follower = getattr(env, 'path_follower', None)
        if path_follower is not None:
            errors = [
                getattr(path_follower, 'cross_track_error', 0.0),
                getattr(path_follower, 'heading_error', 0.0),
                getattr(path_follower, 'pitch_error', 0.0),
            ]
        else:
            errors = [0.0, 0.0, 0.0]
        
        return errors
    
    def get_error_labels(self) -> List[str]:
        """误差标签。"""
        return ['Cross-track [m]', 'Heading [rad]', 'Pitch [rad]']
    
    def get_custom_plot_names(self) -> List[str]:
        """地形跟踪特有图表。"""
        return ['terrain_clearance_history']
    
    def plot_custom_figure(
        self, 
        name: str, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """绘制地形跟踪特有图表。"""
        import matplotlib.pyplot as plt
        
        if name == 'terrain_clearance_history':
            return self._plot_clearance_history(data, save_path)
        
        return super().plot_custom_figure(name, data, save_path)
    
    def _plot_clearance_history(
        self, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """绘制离地高度历史图。"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        task_data = data.get('task_data', [])
        t = data.get('time', np.arange(len(task_data)))
        
        if task_data:
            clearance = [d.get('terrain_clearance', 0) for d in task_data]
            
            # 离地高度
            axes[0].plot(t, clearance, 'b-', linewidth=1.5)
            axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2, label='Seafloor')
            
            # 安全区域标注
            target_clearance = task_data[0].get('target_clearance', 5.0)
            axes[0].axhline(y=target_clearance, color='g', linestyle='--', 
                           alpha=0.7, label=f'Target ({target_clearance}m)')
            axes[0].fill_between(t, 0, clearance, 
                                where=np.array(clearance) > 0, 
                                alpha=0.3, color='blue')
            axes[0].fill_between(t, 0, clearance, 
                                where=np.array(clearance) <= 0, 
                                alpha=0.3, color='red')
            axes[0].set_ylabel('Terrain Clearance [m]')
            axes[0].set_title('Terrain Following - Clearance History')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 位置高度与海底高度对比
            position = data.get('position', [])
            if len(position) > 0:
                position = np.array(position)
                seafloor = [d.get('seafloor_z', 0) for d in task_data]
                
                axes[1].plot(t, position[:len(seafloor), 2], 'b-', linewidth=1.5, label='AUV Depth')
                axes[1].plot(t, seafloor, 'brown', linewidth=2, label='Seafloor')
                axes[1].fill_between(t, seafloor, min(seafloor) - 10, 
                                    color='#8B4513', alpha=0.3)
                axes[1].set_ylabel('Depth [m]')
                axes[1].set_xlabel('Time [s]')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
                axes[1].invert_yaxis()  # 深度向下为正
        
        fig.suptitle('Terrain Following Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def customize_trajectory_plot(
        self, 
        ax: 'Axes3D', 
        data: Dict[str, Any],
        colors: Dict[str, str]
    ) -> None:
        """在轨迹图中绘制参考路径。"""
        reference_path = data.get('reference_path')
        path_waypoints = data.get('path_waypoints')
        terrain = data.get('terrain')
        
        color = colors.get('path', '#16a34a')
        
        # 绘制参考路径
        if reference_path is not None:
            if hasattr(reference_path, 'length') and hasattr(reference_path, '__call__'):
                try:
                    u = np.linspace(0, reference_path.length, 200)
                    pts = np.array([reference_path(u_) for u_ in u])
                    ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                             color=color, linestyle='--', linewidth=2.5, 
                             alpha=0.8, label='Reference', zorder=5)
                    
                    # 在地形上绘制投影（如果有地形）
                    if terrain is not None and hasattr(terrain, 'get_seafloor_z'):
                        terrain_z = np.array([terrain.get_seafloor_z(p[0], p[1]) for p in pts])
                        ax.plot3D(pts[:, 0], pts[:, 1], terrain_z, 
                                 color='#8B4513', linestyle='-', linewidth=1.5, 
                                 alpha=0.5, label='Terrain Profile', zorder=3)
                except Exception:
                    pass
        
        # 绘制航点
        if path_waypoints is not None and len(path_waypoints) > 0:
            wps = np.asarray(path_waypoints)
            ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2], 
                        color=color, s=80, marker='^', 
                        edgecolors='white', linewidths=1.5, 
                        label='Waypoints', zorder=6)
    
    def customize_error_plot(
        self, 
        axes: List['Axes'], 
        data: Dict[str, Any]
    ) -> None:
        """添加离地高度信息。"""
        task_data = data.get('task_data', [])
        if not task_data:
            return
        
        # 在第一个子图中添加离地高度信息
        if len(axes) >= 1:
            t = data.get('time', np.arange(len(task_data)))
            clearance = [d.get('terrain_clearance', 0) for d in task_data]
            
            ax2 = axes[0].twinx()
            ax2.plot(t, clearance, 'orange', linewidth=1, alpha=0.7, label='Clearance')
            ax2.set_ylabel('Clearance [m]', color='orange')
            ax2.tick_params(axis='y', labelcolor='orange')
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算地形跟踪统计。"""
        task_data = data.get('task_data', [])
        errors = data.get('errors', np.zeros((1, 3)))

        stats = {}

        if task_data:
            clearance = [d.get('terrain_clearance', 0) for d in task_data]
            stats['mean_clearance'] = float(np.mean(clearance))
            stats['min_clearance'] = float(np.min(clearance))
            stats['max_clearance'] = float(np.max(clearance))

        if len(errors) > 0:
            errors = np.array(errors)
            stats['mean_cross_track_error'] = float(np.mean(np.abs(errors[:, 0])))

        return stats

    # =========================================================================
    # PyVista 3D 渲染
    # =========================================================================

    def add_pyvista_actors(
        self,
        plotter: 'pv.Plotter',
        env,
        colors: Dict[str, str]
    ) -> None:
        """在 PyVista 场景中添加路径和地形轮廓。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        path = getattr(env, 'path', None)
        terrain = getattr(env, 'terrain', None)

        if path is None:
            return

        color = colors.get('path', '#16a34a')

        # 绘制路径曲线（与 PathFollowingVisualizer 相同）
        if hasattr(path, 'waypoints') and len(path.waypoints) > 1:
            wp = np.asarray(path.waypoints)
            path_line = pv.Spline(wp, n_points=100)
            plotter.add_mesh(path_line, color=color, line_width=3, label='Path')

            # 航点标记
            wp_mesh = pv.PolyData(wp)
            plotter.add_mesh(wp_mesh, color='#228B22', point_size=8,
                           render_points_as_spheres=True, label='Waypoints')

            # 如果有地形，绘制路径在地形上的投影
            if terrain is not None:
                try:
                    u = np.linspace(0, 100, 100)  # 采样 100 个点
                    pts = np.array([path(min(u_, path.length)) for u_ in u])
                    terrain_z = np.array([terrain.get_seafloor_z(p[0], p[1]) for p in pts])

                    # 创建地形投影线
                    terrain_pts = np.column_stack([pts[:, 0], pts[:, 1], terrain_z])
                    terrain_line = pv.Spline(terrain_pts, n_points=100)
                    plotter.add_mesh(terrain_line, color='#8B4513', line_width=1.5,
                                   opacity=0.5, label='Terrain Profile')

                    # 绘制离地高度指示线（每隔一段距离）
                    for i in range(0, len(pts), len(pts) // 10):
                        line = pv.Line(pts[i], terrain_pts[i])
                        plotter.add_mesh(line, color='orange', line_width=1, opacity=0.6)
                except Exception:
                    pass


@register('terrain_following_v2')
class TerrainFollowingV2Visualizer(TerrainFollowingVisualizer):
    """Terrain-following v2 复用地形跟踪可视化组件。"""

    @property
    def task_name(self) -> str:
        return 'terrain_following_v2'

"""
悬停任务可视化器。

负责 HoverEnv 的可视化：目标位置、容差区域等。
"""

from typing import Dict, List, Any, Optional, TYPE_CHECKING
import numpy as np

from .base import TaskVisualizer
from . import register

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.patches import Circle

    try:
        import pyvista as pv
    except ImportError:
        pv = None


@register('hover')
class HoverVisualizer(TaskVisualizer):
    """悬停任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'hover'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制目标位置和容差球。"""
        target = getattr(env, '_target_position', None)
        if target is None:
            return
        
        color = colors.get('target', '#FF6600')
        tolerance = getattr(env, '_position_tolerance', 1.0)
        
        # 目标点
        ax.scatter(*target, c=color, s=200, marker='*', 
                  edgecolors='white', label='Target', zorder=15)
        
        # 容差球（线框）
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 10)
        x = target[0] + tolerance * np.outer(np.cos(u), np.sin(v))
        y = target[1] + tolerance * np.outer(np.sin(u), np.sin(v))
        z = target[2] + tolerance * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(x, y, z, color='#FFAA00', alpha=0.3, linewidth=0.5)
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制目标位置（2D）。"""
        from matplotlib.patches import Circle
        
        target = getattr(env, '_target_position', None)
        if target is None:
            return
        
        color = colors.get('target', '#FF6600')
        tolerance = getattr(env, '_position_tolerance', 1.0)
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        # 目标点
        ax.scatter(target[i1], target[i2], c=color, s=200, marker='*', 
                  edgecolors='white', zorder=15)
        
        # 容差圆
        circle = Circle((target[i1], target[i2]), tolerance, 
                        fill=False, color='#FFAA00', linestyle='--', linewidth=2)
        ax.add_patch(circle)
    
    def get_info_lines(self, env) -> List[str]:
        """返回悬停任务信息。"""
        lines = []
        target = getattr(env, '_target_position', None)
        if target is not None:
            lines.append(f"Target: [{target[0]:.1f}, {target[1]:.1f}, {target[2]:.1f}]")
        tolerance = getattr(env, '_position_tolerance', None)
        if tolerance is not None:
            lines.append(f"Tolerance: {tolerance:.1f} m")
        return lines
    
    def get_error_data(self, env) -> List[float]:
        """获取悬停误差。"""
        target = getattr(env, '_target_position', None)
        vehicle = getattr(env, 'vehicle', None)
        
        if target is None or vehicle is None:
            return [0.0, 0.0, 0.0]
        
        pos_error = np.linalg.norm(vehicle.position - target)
        vel_mag = np.linalg.norm(vehicle.velocity)
        att_error = np.sqrt(vehicle.attitude[0]**2 + vehicle.attitude[1]**2)
        
        return [pos_error, vel_mag, att_error]
    
    def get_error_labels(self) -> List[str]:
        """误差标签。"""
        return ['Position Error [m]', 'Velocity [m/s]', 'Attitude Error [rad]']
    
    def get_custom_plot_names(self) -> List[str]:
        """悬停任务特有图表。"""
        return ['position_convergence']
    
    def plot_custom_figure(
        self, 
        name: str, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """绘制悬停特有图表。"""
        import matplotlib.pyplot as plt
        
        if name == 'position_convergence':
            return self._plot_position_convergence(data, save_path)
        
        return super().plot_custom_figure(name, data, save_path)
    
    def _plot_position_convergence(
        self, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """绘制位置收敛图。"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        t = data.get('time', np.arange(len(data.get('errors', []))))
        errors = data.get('errors', [])
        
        if len(errors) > 0:
            errors = np.array(errors)
            
            # 位置误差
            axes[0].plot(t, errors[:, 0], 'r-', linewidth=1.5)
            axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[0].fill_between(t, 0, errors[:, 0], alpha=0.3, color='r')
            axes[0].set_ylabel('Position Error [m]')
            axes[0].set_title('Position Convergence')
            axes[0].grid(True, alpha=0.3)
            
            # 速度和姿态
            axes[1].plot(t, errors[:, 1], 'b-', linewidth=1.5, label='Velocity [m/s]')
            axes[1].plot(t, np.rad2deg(errors[:, 2]), 'g-', linewidth=1.5, label='Attitude Error [deg]')
            axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            axes[1].set_ylabel('Value')
            axes[1].set_xlabel('Time [s]')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        fig.suptitle('Hover Position Convergence', fontsize=14, fontweight='bold')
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
        """在轨迹图中绘制目标点。"""
        hover_target = data.get('hover_target')
        if hover_target is not None:
            color = colors.get('target', '#FF6600')
            ax.scatter(*hover_target, c=color, s=200, marker='*', 
                      edgecolors='white', linewidths=2, label='Target', zorder=10)
            
            # 绘制容差球
            tolerance = 1.0  # 默认容差
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 10)
            x = hover_target[0] + tolerance * np.outer(np.cos(u), np.sin(v))
            y = hover_target[1] + tolerance * np.outer(np.sin(u), np.sin(v))
            z = hover_target[2] + tolerance * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_wireframe(x, y, z, color=color, alpha=0.2, linewidth=0.5)
    
    def customize_error_plot(
        self, 
        axes: List['Axes'], 
        data: Dict[str, Any]
    ) -> None:
        """自定义悬停误差图表。"""
        if len(axes) >= 2:
            axes[0].set_ylabel('Position Error [m]')
            axes[1].set_ylabel('Value')
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算悬停统计。"""
        errors = data.get('errors', np.zeros((1, 3)))
        if len(errors) == 0:
            return {}

        errors = np.array(errors)
        return {
            'final_position_error': float(errors[-1, 0]) if len(errors) > 0 else 0.0,
            'mean_position_error': float(np.mean(errors[:, 0])),
            'min_position_error': float(np.min(errors[:, 0])),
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
        """在 PyVista 场景中添加目标位置和容差指示。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        target = getattr(env, '_target_position', None)
        if target is None:
            return

        color = colors.get('target', '#FF6600')
        tolerance = getattr(env, '_position_tolerance', 5.0)

        # 1. 中心小球
        center_sphere = pv.Sphere(radius=0.8, center=target)
        plotter.add_mesh(center_sphere, color=color, opacity=0.9, label='Target')

        # 2. 多层圆环（容差范围指示）
        for i, (r_factor, alpha) in enumerate([(1.0, 0.6), (2.0, 0.4), (3.0, 0.25)]):
            ring_radius = tolerance * r_factor
            disc = pv.Disc(center=target, inner=ring_radius - 0.3, outer=ring_radius + 0.3,
                          normal=(0, 0, 1), r_res=1, c_res=32)
            plotter.add_mesh(disc, color='#FF4500', opacity=alpha)

        # 3. 垂直圆柱（向上的位置标记杆）
        pole_height = 8.0
        pole_center = np.array([target[0], target[1], target[2] + pole_height / 2])
        pole = pv.Cylinder(center=pole_center, direction=(0, 0, 1),
                          radius=0.3, height=pole_height)
        plotter.add_mesh(pole, color='#DAA520', opacity=0.8)

    def get_pyvista_actor_names(self) -> List[str]:
        """返回此任务管理的 actor 名称。"""
        return ['target_sphere', 'tolerance_discs', 'target_pole']

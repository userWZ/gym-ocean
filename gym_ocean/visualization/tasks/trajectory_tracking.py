"""
轨迹跟踪任务可视化器。

负责 TrajectoryTrackingEnv 的可视化：参考轨迹、时间标记等。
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


@register('trajectory_tracking')
class TrajectoryTrackingVisualizer(TaskVisualizer):
    """轨迹跟踪任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'trajectory_tracking'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制参考轨迹。"""
        traj = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if traj is None:
            return
        
        color = '#9932CC'  # 深紫色
        
        # 获取轨迹点
        pts = self._get_trajectory_points(traj)
        if pts is None or len(pts) < 2:
            return
        
        # 绘制轨迹线
        ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                 color=color, linestyle='--', linewidth=2, label='Ref Traj')
        
        # 起点和终点标记
        ax.scatter(*pts[0], c='#00FF00', s=100, marker='o', zorder=15, label='Start')
        ax.scatter(*pts[-1], c='#FF0000', s=100, marker='x', zorder=15, label='End')
    
    def _get_trajectory_points(self, traj, n_samples: int = 100) -> Optional[np.ndarray]:
        """从轨迹对象获取采样点。"""
        if hasattr(traj, 'positions') and len(traj.positions) > 1:
            return np.array(traj.positions)
        elif hasattr(traj, 'waypoints') and len(traj.waypoints) > 1:
            return np.array(traj.waypoints)
        elif hasattr(traj, 'get_position'):
            duration = getattr(traj, 'duration', 100.0)
            t_samples = np.linspace(0, duration, n_samples)
            try:
                return np.array([traj.get_position(t) for t in t_samples])
            except Exception:
                return None
        return None
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制参考轨迹（2D）。"""
        traj = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if traj is None:
            return
        
        color = '#9932CC'
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        pts = self._get_trajectory_points(traj)
        if pts is None or len(pts) < 2:
            return
        
        ax.plot(pts[:, i1], pts[:, i2], 
               color=color, linestyle='--', linewidth=2, label='Ref Traj')
        ax.scatter(pts[0, i1], pts[0, i2], c='#00FF00', s=100, marker='o', zorder=15)
        ax.scatter(pts[-1, i1], pts[-1, i2], c='#FF0000', s=100, marker='x', zorder=15)
    
    def get_info_lines(self, env) -> List[str]:
        """返回轨迹跟踪信息。"""
        lines = []
        traj = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if traj is not None:
            if hasattr(traj, 'duration'):
                lines.append(f"Duration: {traj.duration:.1f} s")
            pts = self._get_trajectory_points(traj)
            if pts is not None:
                length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
                lines.append(f"Traj Length: {length:.1f} m")
        return lines
    
    def get_error_data(self, env) -> List[float]:
        """获取轨迹跟踪误差。"""
        # 类似路径跟踪
        path_follower = getattr(env, 'path_follower', None)
        if path_follower is not None:
            return [
                getattr(path_follower, 'cross_track_error', 0.0),
                getattr(path_follower, 'heading_error', 0.0),
                getattr(path_follower, 'pitch_error', 0.0),
            ]
        
        # 如果有专门的轨迹跟踪器
        traj_tracker = getattr(env, 'trajectory_tracker', None)
        if traj_tracker is not None:
            return [
                getattr(traj_tracker, 'position_error', 0.0),
                getattr(traj_tracker, 'velocity_error', 0.0),
                getattr(traj_tracker, 'timing_error', 0.0),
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
        """在轨迹图中绘制参考轨迹。"""
        reference_path = data.get('reference_path')
        if reference_path is not None:
            pts = self._get_trajectory_points(reference_path)
            if pts is not None and len(pts) > 1:
                ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                         color='#9932CC', linestyle='--', linewidth=2.5, 
                         alpha=0.8, label='Reference')
                ax.scatter(*pts[0], c='#00FF00', s=100, marker='o', zorder=15)
                ax.scatter(*pts[-1], c='#FF0000', s=100, marker='x', zorder=15)
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算轨迹跟踪统计。"""
        errors = data.get('errors', np.zeros((1, 3)))
        if len(errors) == 0:
            return {}

        errors = np.array(errors)
        return {
            'mean_tracking_error': float(np.mean(np.abs(errors[:, 0]))),
            'max_tracking_error': float(np.max(np.abs(errors[:, 0]))),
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
        """在 PyVista 场景中添加参考轨迹。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        trajectory = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if trajectory is None:
            return

        # 获取轨迹点
        positions = None
        if hasattr(trajectory, 'positions') and len(trajectory.positions) > 1:
            positions = np.array(trajectory.positions)
        elif hasattr(trajectory, 'waypoints') and len(trajectory.waypoints) > 1:
            positions = np.array(trajectory.waypoints)
        elif hasattr(trajectory, 'get_position'):
            # 时间参数化轨迹：采样生成点
            duration = getattr(trajectory, 'duration', 100.0)
            t_samples = np.linspace(0, duration, 100)
            positions = np.array([trajectory.get_position(t) for t in t_samples])

        if positions is not None and len(positions) > 1:
            # 绘制参考轨迹线
            ref_line = pv.Spline(positions, n_points=200)
            plotter.add_mesh(ref_line, color='#9932CC', line_width=4, label='Reference')

            # 起点终点标记
            start = pv.Sphere(radius=1.0, center=positions[0])
            plotter.add_mesh(start, color='#00FF00', opacity=0.9, label='Start')
            end = pv.Sphere(radius=1.0, center=positions[-1])
            plotter.add_mesh(end, color='#FF0000', opacity=0.9, label='End')

    def get_pyvista_actor_names(self) -> List[str]:
        """返回此任务管理的 actor 名称。"""
        return ['reference_trajectory', 'start_marker', 'end_marker']

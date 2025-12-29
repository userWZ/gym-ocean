"""
对接任务可视化器。

负责 DockingEnv 的可视化：对接站、进近锥、信标灯等。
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


@register('docking')
class DockingVisualizer(TaskVisualizer):
    """对接任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'docking'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制对接站和进近通道。"""
        dock_pos = getattr(env, '_docking_position', None)
        if dock_pos is None:
            return
        
        color = colors.get('dock', '#8B0000')
        station = getattr(env, 'docking_station', {})
        approach_dir = np.array(station.get('approach_direction', [1, 0, 0]))
        
        # 绘制对接站模型
        self._draw_docking_station(ax, dock_pos, approach_dir, station, color)
        
        # 进近走廊
        corridor_length = 15.0
        end_pos = dock_pos + approach_dir * corridor_length
        ax.plot([dock_pos[0], end_pos[0]], 
               [dock_pos[1], end_pos[1]], 
               [dock_pos[2], end_pos[2]], 
               'g--', linewidth=2, alpha=0.7, label='Approach')
    
    def _draw_docking_station(
        self, 
        ax: 'Axes3D', 
        position: np.ndarray,
        approach_dir: np.ndarray,
        station_config: Dict,
        color: str
    ) -> None:
        """绘制对接站 3D 模型。"""
        radius = station_config.get('radius', 3.0)
        height = station_config.get('height', 4.0)
        
        # 主体圆柱
        theta = np.linspace(0, 2 * np.pi, 20)
        z_cyl = np.linspace(-height / 2, height / 2, 10)
        Theta, Z = np.meshgrid(theta, z_cyl)
        X = radius * np.cos(Theta) + position[0]
        Y = radius * np.sin(Theta) + position[1]
        Z = Z + position[2]
        
        ax.plot_surface(X, Y, Z, color=color, alpha=0.6, linewidth=0)
        
        # 对接口（沿进近方向突出）
        dock_length = radius * 2
        end_pos = position + approach_dir * dock_length
        ax.plot([position[0], end_pos[0]], 
               [position[1], end_pos[1]], 
               [position[2], end_pos[2]], 
               color='yellow', linewidth=4, zorder=20)
        
        # 信标灯
        for angle in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
            bx = position[0] + (radius + 0.5) * np.cos(angle)
            by = position[1] + (radius + 0.5) * np.sin(angle)
            bz = position[2] + height / 2 + 0.5
            ax.scatter(bx, by, bz, c='yellow', s=60, marker='o', zorder=25)
        
        # 中心标记
        ax.scatter(*position, c='yellow', s=100, marker='*', zorder=25, label='Dock')
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制对接站（2D）。"""
        dock_pos = getattr(env, '_docking_position', None)
        if dock_pos is None:
            return
        
        color = colors.get('dock', '#8B0000')
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        ax.scatter(dock_pos[i1], dock_pos[i2], c=color, s=300, marker='s', 
                  edgecolors='white', zorder=15, label='Dock')
    
    def get_info_lines(self, env) -> List[str]:
        """返回对接任务信息。"""
        lines = []
        dock_pos = getattr(env, '_docking_position', None)
        if dock_pos is not None:
            lines.append(f"Dock: [{dock_pos[0]:.1f}, {dock_pos[1]:.1f}, {dock_pos[2]:.1f}]")
        station = getattr(env, 'docking_station', {})
        if station:
            lines.append(f"Radius: {station.get('radius', 3.0):.1f} m")
        return lines
    
    def get_error_data(self, env) -> List[float]:
        """获取对接误差。"""
        dock_pos = getattr(env, '_docking_position', None)
        vehicle = getattr(env, 'vehicle', None)
        
        if dock_pos is None or vehicle is None:
            return [0.0, 0.0, 0.0]
        
        # 距离误差
        distance = np.linalg.norm(vehicle.position - dock_pos)
        
        # 角度误差（与进近方向的偏离）
        station = getattr(env, 'docking_station', {})
        approach_dir = np.array(station.get('approach_direction', [1, 0, 0]))
        to_auv = vehicle.position - dock_pos
        if np.linalg.norm(to_auv) > 0.01:
            to_auv_norm = to_auv / np.linalg.norm(to_auv)
            angle_error = np.arccos(np.clip(np.dot(to_auv_norm, approach_dir), -1, 1))
        else:
            angle_error = 0.0
        
        # 速度
        velocity = np.linalg.norm(vehicle.velocity)
        
        return [distance, angle_error, velocity]
    
    def get_error_labels(self) -> List[str]:
        """误差标签。"""
        return ['Distance [m]', 'Angle Error [rad]', 'Velocity [m/s]']
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算对接统计。"""
        errors = data.get('errors', np.zeros((1, 3)))
        if len(errors) == 0:
            return {}

        errors = np.array(errors)
        return {
            'final_distance': float(errors[-1, 0]) if len(errors) > 0 else 0.0,
            'min_distance': float(np.min(errors[:, 0])),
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
        """在 PyVista 场景中添加对接站和进近通道。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        dock_pos = getattr(env, '_docking_position', None)
        if dock_pos is None:
            return

        station = getattr(env, 'docking_station', {})
        approach_dir = np.array(station.get('approach_direction', [1, 0, 0]))
        approach_dir = np.array(approach_dir)

        # 获取配置参数
        radius = station.get('radius', 3.0)
        height = station.get('height', 2.0)

        # 对接站主体
        dock = pv.Cylinder(center=dock_pos, direction=(0, 0, 1), radius=radius, height=height)
        plotter.add_mesh(dock, color='#8B0000', opacity=0.9, label='Dock')

        # 对接口
        opening = station.get('dock_opening', {})
        open_radius = opening.get('radius', 1.5)
        open_depth = opening.get('depth', 2.0)
        open_center = dock_pos + approach_dir * radius
        dock_opening = pv.Cylinder(center=open_center, direction=approach_dir,
                                  radius=open_radius, height=open_depth)
        plotter.add_mesh(dock_opening, color='#DC143C', opacity=0.9)

        # 进近通道
        cone_config = station.get('approach_cone', {})
        if cone_config.get('visible', True):
            cone_length = cone_config.get('length', 15.0)
            cone_angle = np.deg2rad(cone_config.get('angle', 30))
            cone_radius = cone_length * np.tan(cone_angle / 2)
            cone_center = dock_pos + approach_dir * (radius + cone_length / 2)
            approach_cone = pv.Cone(center=cone_center, direction=-approach_dir,
                                   height=cone_length, radius=cone_radius)
            plotter.add_mesh(approach_cone, color='#00FF00', opacity=0.15)

        # 信标灯
        beacon_config = station.get('beacons', {})
        n_beacons = beacon_config.get('count', 4)
        beacon_radius = beacon_config.get('radius', 0.4)
        beacon_color = beacon_config.get('color', 'yellow')
        color_map = {'yellow': '#FFFF00', 'red': '#FF0000', 'green': '#00FF00', 'blue': '#0000FF'}
        bc = color_map.get(beacon_color, '#FFFF00')
        for i in range(n_beacons):
            angle = i * 2 * np.pi / n_beacons
            beacon_pos = dock_pos + np.array([0, (radius + 0.5) * np.cos(angle), (radius + 0.5) * np.sin(angle)])
            beacon = pv.Sphere(radius=beacon_radius, center=beacon_pos)
            plotter.add_mesh(beacon, color=bc, opacity=0.9)

    def get_pyvista_actor_names(self) -> List[str]:
        """返回此任务管理的 actor 名称。"""
        return ['dock_cylinder', 'dock_opening', 'approach_cone', 'beacons']

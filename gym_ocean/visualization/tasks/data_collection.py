"""
数据采集任务可视化器。

负责 DataCollectionEnv 的可视化：传感器节点、采集进度等。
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


@register('data_collection')
class DataCollectionVisualizer(TaskVisualizer):
    """数据采集任务可视化器。"""
    
    @property
    def task_name(self) -> str:
        return 'data_collection'
    
    def draw_3d_elements(
        self, 
        ax: 'Axes3D', 
        env, 
        colors: Dict[str, str]
    ) -> None:
        """绘制传感器节点。"""
        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if not nodes:
            return
        
        target_idx = getattr(env, '_target_node_idx', -1)
        terrain = getattr(env, 'terrain', None)
        
        target_color = colors.get('sensor_target', '#FFD700')
        normal_color = colors.get('sensor_normal', '#00CED1')
        
        for i, node in enumerate(nodes):
            pos = node.position if hasattr(node, 'position') else None
            if pos is None:
                continue
            
            is_target = (i == target_idx)
            color = target_color if is_target else normal_color
            
            # 获取海底高度
            if terrain is not None:
                z = terrain.get_seafloor_z(pos[0], pos[1]) + 1.0
            else:
                z = pos[2]
            
            # 绘制节点
            ax.scatter(pos[0], pos[1], z, c=color, 
                      s=150 if is_target else 80,
                      marker='*' if is_target else 'o', 
                      edgecolors='white', zorder=12)
            
            # 目标节点添加采集范围
            if is_target:
                collection_radius = getattr(env, '_collection_radius', 15.0)
                u = np.linspace(0, 2 * np.pi, 30)
                v = np.linspace(0, np.pi / 2, 10)  # 半球
                x = pos[0] + collection_radius * np.outer(np.cos(u), np.sin(v))
                y = pos[1] + collection_radius * np.outer(np.sin(u), np.sin(v))
                z_sphere = z + collection_radius * np.outer(np.ones_like(u), np.cos(v))
                ax.plot_wireframe(x, y, z_sphere, color='green', alpha=0.2, linewidth=0.5)
    
    def draw_2d_elements(
        self, 
        ax: 'Axes', 
        env, 
        colors: Dict[str, str], 
        view: str = 'xy'
    ) -> None:
        """绘制传感器节点（2D）。"""
        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if not nodes:
            return
        
        target_idx = getattr(env, '_target_node_idx', -1)
        target_color = colors.get('sensor_target', '#FFD700')
        normal_color = colors.get('sensor_normal', '#00CED1')
        i1, i2 = (0, 1) if view == 'xy' else (0, 2)
        
        for i, node in enumerate(nodes):
            pos = node.position if hasattr(node, 'position') else None
            if pos is None:
                continue
            
            is_target = (i == target_idx)
            color = target_color if is_target else normal_color
            
            ax.scatter(pos[i1], pos[i2], c=color,
                      s=120 if is_target else 60, 
                      edgecolors='white', zorder=12)
    
    def get_info_lines(self, env) -> List[str]:
        """返回数据采集信息。"""
        lines = []
        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if nodes:
            lines.append(f"Sensor Nodes: {len(nodes)}")
        target_idx = getattr(env, '_target_node_idx', None)
        if target_idx is not None:
            lines.append(f"Current Target: Node {target_idx}")
        collected = getattr(env, '_collected_count', 0)
        lines.append(f"Collected: {collected}")
        return lines
    
    def collect_step_data(self, env, action: np.ndarray) -> Dict[str, Any]:
        """收集采集进度数据。"""
        return {
            'collected_count': getattr(env, '_collected_count', 0),
            'target_node_idx': getattr(env, '_target_node_idx', -1),
            'collection_progress': getattr(env, '_collection_progress', 0.0),
        }
    
    def get_error_data(self, env) -> List[float]:
        """获取采集相关误差。"""
        target_idx = getattr(env, '_target_node_idx', -1)
        nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        vehicle = getattr(env, 'vehicle', None)
        
        if nodes is None or vehicle is None or target_idx < 0 or target_idx >= len(nodes):
            return [0.0, 0.0, 0.0]
        
        target_pos = nodes[target_idx].position
        distance = np.linalg.norm(vehicle.position - target_pos)
        collection_radius = getattr(env, '_collection_radius', 15.0)
        in_range = 1.0 if distance <= collection_radius else 0.0
        progress = getattr(env, '_collection_progress', 0.0)
        
        return [distance, in_range, progress]
    
    def get_error_labels(self) -> List[str]:
        """误差标签。"""
        return ['Distance to Target [m]', 'In Range', 'Collection Progress']
    
    def get_custom_plot_names(self) -> List[str]:
        """数据采集特有图表。"""
        return ['collection_progress']
    
    def plot_custom_figure(
        self, 
        name: str, 
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> 'plt.Figure':
        """绘制采集进度图。"""
        import matplotlib.pyplot as plt
        
        if name == 'collection_progress':
            fig, ax = plt.subplots(figsize=(10, 4))
            
            task_data = data.get('task_data', [])
            if task_data:
                t = range(len(task_data))
                collected = [d.get('collected_count', 0) for d in task_data]
                ax.plot(t, collected, 'g-', linewidth=2)
                ax.fill_between(t, 0, collected, alpha=0.3, color='green')
                ax.set_xlabel('Step')
                ax.set_ylabel('Nodes Collected')
                ax.set_title('Data Collection Progress')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            if save_path:
                fig.savefig(save_path, dpi=150, bbox_inches='tight')
            return fig
        
        return super().plot_custom_figure(name, data, save_path)
    
    def get_summary_stats(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """计算采集统计。"""
        task_data = data.get('task_data', [])
        if not task_data:
            return {}

        final_collected = task_data[-1].get('collected_count', 0) if task_data else 0
        return {
            'total_collected': final_collected,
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
        """在 PyVista 场景中添加传感器节点。"""
        try:
            import pyvista as pv
        except ImportError:
            return

        sensor_nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if not sensor_nodes:
            return

        target_idx = getattr(env, '_target_node_idx', -1)
        collection_radius = getattr(env, '_collection_radius', 15.0)
        terrain = getattr(env, 'terrain', None)

        target_color = colors.get('sensor_target', '#FFD700')
        normal_color = colors.get('sensor_normal', '#00CED1')

        for i, node in enumerate(sensor_nodes):
            pos = node.position if hasattr(node, 'position') else None
            if pos is None:
                continue

            is_target = (i == target_idx)
            color = target_color if is_target else normal_color

            # 使用地形查询确保贴合地面
            if terrain is not None:
                seafloor_z = terrain.get_seafloor_z(pos[0], pos[1])
            else:
                seafloor_z = pos[2] - 1.5

            # 缩小传感器尺寸，底座底部贴合地面
            base_bottom_z = seafloor_z + 0.2
            base_height = 0.5
            base_center_z = base_bottom_z + base_height / 2
            base = pv.Cylinder(center=(pos[0], pos[1], base_center_z), direction=(0, 0, 1),
                              radius=1.0, height=base_height)
            plotter.add_mesh(base, color=color, opacity=0.9)

            # 主体
            body_bottom_z = base_bottom_z + base_height
            body_height = 1.0
            body_center_z = body_bottom_z + body_height / 2
            body = pv.Cylinder(center=(pos[0], pos[1], body_center_z), direction=(0, 0, 1),
                              radius=0.5, height=body_height)
            plotter.add_mesh(body, color=color, opacity=0.9)

            # 天线
            antenna_bottom_z = body_bottom_z + body_height
            antenna_height = 1.0
            antenna_center_z = antenna_bottom_z + antenna_height / 2
            antenna = pv.Cylinder(center=(pos[0], pos[1], antenna_center_z), direction=(0, 0, 1),
                                 radius=0.08, height=antenna_height)
            plotter.add_mesh(antenna, color='#A0A0A0', opacity=0.9)

            # 采集范围（仅目标节点）
            if is_target:
                zone = pv.Sphere(radius=collection_radius, center=pos)
                plotter.add_mesh(zone, color='#00FF00', opacity=0.1)

            # 缓冲指示灯
            buffer_ratio = getattr(node, 'buffer_ratio', 0)
            if buffer_ratio < 0.3:
                indicator_color = '#00FF00'
            elif buffer_ratio < 0.7:
                indicator_color = '#FFFF00'
            else:
                indicator_color = '#FF0000'
            indicator_z = antenna_center_z + antenna_height / 2 + 0.5
            indicator = pv.Sphere(radius=0.5, center=(pos[0], pos[1], indicator_z))
            plotter.add_mesh(indicator, color=indicator_color, opacity=0.9)

    def update_pyvista_actors(
        self,
        plotter: 'pv.Plotter',
        env,
        actors: Dict[str, Any],
        colors: Dict[str, str]
    ) -> Dict[str, Any]:
        """更新传感器节点的动态状态（如指示灯颜色）。"""
        # 指示灯颜色可能根据缓冲状态变化
        return actors

    def get_pyvista_actor_names(self) -> List[str]:
        """返回此任务管理的 actor 名称。"""
        return ['sensor_base', 'sensor_body', 'sensor_antenna', 'sensor_zone', 'sensor_indicator']

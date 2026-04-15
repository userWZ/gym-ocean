#!/usr/bin/env python3
"""
静态 AUV 可视化模块 (Matplotlib)

提供 gym-ocean 环境的静态可视化：
1. plot_initial_state() - 环境初始状态可视化
2. plot_rollout_results() - Episode 后分析图表

实时 3D 渲染请使用 PyVistaRenderer。

采用插件化架构，任务特定可视化由 visualization.tasks 模块提供。
"""
from typing import Optional, Dict, Any, Tuple, List
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from ..config import VisualizationConfig, DataHistory
from ..tasks import get_visualizer, TaskVisualizer
from ..plots.scene import (
    draw_3d_scene_base, setup_3d_axes, draw_ocean_cube, 
    draw_water_surface, draw_obstacles_3d, draw_terrain_3d, 
    draw_terrain_contours, draw_current_field, draw_fls_beams_3d
)

from ..plots.scene import (
    draw_3d_scene_base, setup_3d_axes, draw_ocean_cube, 
    draw_water_surface, draw_obstacles_3d, draw_terrain_3d, 
    draw_terrain_contours, draw_current_field
)
from ..plots.vehicle import draw_auv_model
from ..plots.state_plots import (
    plot_state_history, plot_control_history, 
    plot_error_history, plot_summary
)
from ..plots.trajectory import plot_trajectory_3d
from ..utils import resolve_bounds


class AUVVisualizer:
    """Refactored visualizer using decoupled plots modules."""

    def __init__(self, config: Optional[VisualizationConfig] = None):
            self.config = config or VisualizationConfig()
            self.history = DataHistory(maxlen=self.config.history_length)
            self._task_visualizer: Optional[TaskVisualizer] = None

    def _get_task_visualizer(self, env) -> Optional[TaskVisualizer]:
            """获取或创建任务可视化器。"""
            task_name = getattr(env, 'task_name', None)
            if task_name and (self._task_visualizer is None or 
                              self._task_visualizer.task_name != task_name):
                self._task_visualizer = get_visualizer(task_name)
                self.history.set_task_visualizer(self._task_visualizer)
            return self._task_visualizer

    def update(self, env, action: np.ndarray) -> None:
            """收集当前步数据（DataHistory.update 的便捷方法）。"""
            self._get_task_visualizer(env)
            self.history.update(env, action)

    def plot_initial_state(
            self,
            env,
            save_path: Optional[str] = None,
            figsize: Optional[Tuple[int, int]] = None
        ) -> plt.Figure:
            """环境 reset 后可视化。"""
            figsize = figsize or self.config.figsize
            fig = plt.figure(figsize=figsize)
            
            ax_3d = fig.add_subplot(2, 2, 1, projection='3d')
            ax_top = fig.add_subplot(2, 2, 2)
            ax_side = fig.add_subplot(2, 2, 3)
            ax_info = fig.add_subplot(2, 2, 4)
            
            self._draw_3d_view(ax_3d, env)
            self._draw_top_view(ax_top, env)
            self._draw_side_view(ax_side, env)
            self._draw_info_panel(ax_info, env)
            
            fig.suptitle('Environment Initial State', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                fig.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Saved: {save_path}")
            
            return fig

    def _draw_3d_view(self, ax, env):
            """绘制 3D 环境视图（初始状态）。"""
            colors = self.config.colors
            bounds = resolve_bounds(env)
            
            # 绘制场景基础
            draw_3d_scene_base(
                ax, bounds, 
                getattr(env, 'terrain', None), 
                getattr(env, 'obstacles', None)
            )
            
            # 任务特定元素
            task_viz = self._get_task_visualizer(env)
            if task_viz:
                task_viz.draw_3d_elements(ax, env, colors)
            
            # 车辆
            if hasattr(env, 'vehicle') and env.vehicle is not None:
                draw_auv_model(ax, env.vehicle, colors['vehicle'])
            
            # FLS 声纳探测
            draw_fls_beams_3d(ax, env, color='#10b981')
            
            setup_3d_axes(ax, bounds, '3D View')

    def _draw_top_view(self, ax, env):
            """绘制俯视图（XY）。"""
            colors = self.config.colors
            bounds = resolve_bounds(env)
            
            # 1. 地形深度等高线
            if hasattr(env, 'terrain') and env.terrain is not None:
                draw_terrain_contours(ax, env.terrain, bounds)
            
            # 2. 海流场
            if hasattr(env, 'current') and env.current is not None:
                draw_current_field(ax, env.current, bounds)
            
            # 3. 障碍物
            if hasattr(env, 'obstacles') and env.obstacles:
                for obs in env.obstacles:
                    circle = Circle((obs.position[0], obs.position[1]), obs.radius,
                                   color=colors['obstacle'], alpha=0.6)
                    ax.add_patch(circle)
            
            # 4. 任务特定元素
            task_viz = self._get_task_visualizer(env)
            if task_viz:
                task_viz.draw_2d_elements(ax, env, colors, view='xy')
            
            # 5. 车辆
            if hasattr(env, 'vehicle') and env.vehicle is not None:
                pos = env.vehicle.position
                yaw = env.vehicle.attitude[2]
                ax.scatter(pos[0], pos[1], c=colors['vehicle'], s=100, marker='o',
                          edgecolors='white', linewidths=2, zorder=10)
                ax.arrow(pos[0], pos[1], 5*np.cos(yaw), 5*np.sin(yaw),
                        head_width=2, head_length=1, fc=colors['vehicle'], ec=colors['vehicle'])
            
            ax.set_xlabel('North [m]')
            ax.set_ylabel('East [m]')
            ax.set_title('Top View (XY) + Current')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

    def _draw_side_view(self, ax, env):
            """绘制侧视图（XZ）。"""
            colors = self.config.colors
            bounds = resolve_bounds(env)
            
            # 水面
            ax.axhline(y=0, color=colors['water_surface'], linewidth=3, alpha=0.9, label='Surface')
            ax.fill_between([bounds['x'][0], bounds['x'][1]], 0, 2, 
                           color=colors['water_surface'], alpha=0.3)
            
            # 任务特定元素
            task_viz = self._get_task_visualizer(env)
            if task_viz:
                task_viz.draw_2d_elements(ax, env, colors, view='xz')
            
            # 车辆
            if hasattr(env, 'vehicle') and env.vehicle is not None:
                pos = env.vehicle.position
                ax.scatter(pos[0], pos[2], c=colors['vehicle'], s=100, marker='o',
                          edgecolors='white', linewidths=2, zorder=10, label='AUV')
            
            # 海底
            ax.axhline(y=bounds['z'][0], color='#8B7355', linewidth=2, alpha=0.8, label='Seafloor')
            ax.fill_between([bounds['x'][0], bounds['x'][1]], bounds['z'][0], 
                           bounds['z'][0]-5, color='#8B7355', alpha=0.5)
            
            ax.set_xlim(bounds['x'])
            ax.set_ylim([bounds['z'][0]-5, 5])
            ax.set_xlabel('North [m]')
            ax.set_ylabel('Depth [m]')
            ax.set_title('Side View (XZ)')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right', fontsize=8)

    def _draw_info_panel(self, ax, env):
            """绘制信息面板。"""
            ax.axis('off')
            lines = ["Environment Configuration", "=" * 30]
            
            if hasattr(env, 'task_name'):
                lines.append(f"Task: {env.task_name}")
            if hasattr(env, 'vehicle') and env.vehicle is not None:
                pos = env.vehicle.position
                lines.append(f"Position: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}]")
            if hasattr(env, 'obstacles'):
                lines.append(f"Obstacles: {len(env.obstacles)}")
            if hasattr(env, 'terrain') and env.terrain is not None:
                lines.append("Terrain: Enabled")
            
            # 任务特定信息
            task_viz = self._get_task_visualizer(env)
            if task_viz:
                lines.extend(task_viz.get_info_lines(env))
            
            ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            ax.set_title('Info')

    def plot_rollout_results(
            self,
            save_dir: Optional[str] = None,
            show: bool = True,
            termination_reason: str = None,
            termination_details: Dict = None,
            is_success: bool = None,
        ) -> Dict[str, plt.Figure]:
            """绘制 rollout 结果图表。"""
            if len(self.history) < 2:
                print("Warning: Not enough data")
                return {}
            
            data = self.history.to_arrays()
            figures = {}
            
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            
            # 标准图表
            fig = plot_trajectory_3d(data, self._task_visualizer, self.config)
            figures['trajectory'] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, 'trajectory_3d.png'), dpi=150)
            
            fig = plot_state_history(data)
            figures['state'] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, 'state_history.png'), dpi=150)
            
            fig = plot_control_history(data)
            figures['control'] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, 'control_history.png'), dpi=150)
            
            fig = plot_error_history(data, self._task_visualizer, self.config)
            figures['error'] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, 'error_history.png'), dpi=150)
            
            fig = plot_summary(data, self._task_visualizer, termination_reason, termination_details, is_success, self.config)
            figures['summary'] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, 'summary.png'), dpi=150)
            
            # 任务特有图表
            if self._task_visualizer:
                custom_plots = self._task_visualizer.get_custom_plot_names()
                for name in custom_plots:
                    try:
                        save_path = os.path.join(save_dir, f'{name}.png') if save_dir else None
                        fig = self._task_visualizer.plot_custom_figure(name, data, save_path)
                        figures[name] = fig
                    except Exception as e:
                        print(f"Warning: Failed to plot {name}: {e}")
            
            if save_dir:
                print(f"Saved {len(figures)} figures to: {save_dir}")
            
            if show:
                plt.show()
            
            return figures

def plot_environment(env, save_path: Optional[str] = None, **kwargs) -> plt.Figure:
    """快速可视化环境。"""
    return AUVVisualizer().plot_initial_state(env, save_path=save_path, **kwargs)

def create_visualizer(**kwargs) -> AUVVisualizer:
    """创建可视化器实例。"""
    return AUVVisualizer(**kwargs)
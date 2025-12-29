#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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


class AUVVisualizer:
    """
    静态 AUV 可视化系统。
    
    使用插件化架构，任务特定可视化通过 TaskVisualizer 实现。
    
    Usage:
        viz = AUVVisualizer()
        
        # 环境 reset 后
        viz.plot_initial_state(env, save_path='initial.png')
        
        # Episode 过程中
        for step in range(max_steps):
            obs, reward, done, _, info = env.step(action)
            viz.update(env, action)
            if done: break
        
        # Episode 结束后
        viz.plot_rollout_results(save_dir='./results')
    """
    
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
    
    # =========================================================================
    # 1. 初始状态可视化
    # =========================================================================
    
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
    
    def _draw_3d_scene_base(
        self, 
        ax, 
        bounds: Dict, 
        terrain=None, 
        obstacles=None
    ) -> None:
        """
        绘制 3D 场景基础元素（地形/海洋立方体、水面、障碍物）。
        
        由 plot_initial_state 和 plot_rollout_results 共享。
        """
        colors = self.config.colors
        
        # 1. 地形或海洋立方体
        if terrain is not None:
            self._draw_terrain_3d(ax, terrain, bounds)
        else:
            self._draw_ocean_cube(ax, bounds)
        
        # 2. 水面
        self._draw_water_surface(ax, bounds)
        
        # 3. 障碍物
        if obstacles:
            self._draw_obstacles_3d(ax, obstacles, colors)
    
    def _setup_3d_axes(self, ax, bounds: Dict, title: str = '3D View') -> None:
        """配置 3D 坐标轴。"""
        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')
        ax.set_xlim(bounds['x'])
        ax.set_ylim(bounds['y'])
        ax.set_zlim(bounds['z'])
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(title)
    
    def _draw_3d_view(self, ax, env):
        """绘制 3D 环境视图（初始状态）。"""
        colors = self.config.colors
        bounds = self._get_bounds(env)
        
        # 绘制场景基础
        self._draw_3d_scene_base(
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
            self._draw_auv_model(ax, env.vehicle, colors['vehicle'])
        
        self._setup_3d_axes(ax, bounds, '3D View')
    
    def _draw_top_view(self, ax, env):
        """绘制俯视图（XY）。"""
        colors = self.config.colors
        bounds = self._get_bounds(env)
        
        # 1. 地形深度等高线
        if hasattr(env, 'terrain') and env.terrain is not None:
            self._draw_terrain_contours(ax, env.terrain, bounds)
        
        # 2. 海流场
        if hasattr(env, 'current') and env.current is not None:
            self._draw_current_field(ax, env.current, bounds)
        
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
        bounds = self._get_bounds(env)
        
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
    
    # =========================================================================
    # 2. Rollout 结果
    # =========================================================================
    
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
        fig = self._plot_trajectory_3d(data)
        figures['trajectory'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'trajectory_3d.png'), dpi=150)
        
        fig = self._plot_state_history(data)
        figures['state'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'state_history.png'), dpi=150)
        
        fig = self._plot_control_history(data)
        figures['control'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'control_history.png'), dpi=150)
        
        fig = self._plot_error_history(data)
        figures['error'] = fig
        if save_dir:
            fig.savefig(os.path.join(save_dir, 'error_history.png'), dpi=150)
        
        fig = self._plot_summary(data, termination_reason, termination_details, is_success)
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
    
    def _plot_trajectory_3d(self, data: Dict) -> plt.Figure:
        """绘制 3D 轨迹对比。"""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        colors = self.config.colors
        positions = data['position']
        bounds = self._get_bounds(data)

        # 绘制场景基础
        self._draw_3d_scene_base(ax, bounds, data.get('terrain'), data.get('obstacles'))

        # 任务特定轨迹元素
        if self._task_visualizer:
            self._task_visualizer.customize_trajectory_plot(ax, data, colors)

        # 实际轨迹 + 起点/终点（使用高 zorder 确保显示在地形之上）
        ax.plot3D(positions[:, 0], positions[:, 1], positions[:, 2],
                 color=colors['trajectory'], linewidth=2.5, label='Actual', zorder=10)
        ax.scatter(*positions[0], c=colors['start'], s=150, marker='o',
                  edgecolors='white', linewidths=1.5, label='Start', zorder=11)
        ax.scatter(*positions[-1], c=colors['goal'], s=150, marker='x',
                  linewidths=1.5, label='End', zorder=11)

        self._setup_3d_axes(ax, bounds, 'Trajectory Comparison')
        plt.tight_layout()
        return fig
    
    def _plot_state_history(self, data: Dict) -> plt.Figure:
        """绘制状态历史。"""
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        t = data['time']
        
        axes[0].plot(t, data['position'][:, 0], 'r-', label='N')
        axes[0].plot(t, data['position'][:, 1], 'g-', label='E')
        axes[0].plot(t, data['position'][:, 2], 'b-', label='D')
        axes[0].set_ylabel('Position [m]')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(t, data['velocity'][:, 0], 'r-', label='u')
        axes[1].plot(t, data['velocity'][:, 1], 'g-', label='v')
        axes[1].plot(t, data['velocity'][:, 2], 'b-', label='w')
        axes[1].set_ylabel('Velocity [m/s]')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(t, np.rad2deg(data['attitude'][:, 0]), 'r-', label='Roll')
        axes[2].plot(t, np.rad2deg(data['attitude'][:, 1]), 'g-', label='Pitch')
        axes[2].plot(t, np.rad2deg(data['attitude'][:, 2]), 'b-', label='Yaw')
        axes[2].set_ylabel('Attitude [deg]')
        axes[2].set_xlabel('Time [s]')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        fig.suptitle('State History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def _plot_control_history(self, data: Dict) -> plt.Figure:
        """绘制控制历史。"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        t = data['time']
        
        actions = data['action']
        if actions.shape[1] >= 3:
            axes[0].plot(t, actions[:, 0], 'r-', label='a[0]')
            axes[0].plot(t, actions[:, 1], 'g-', label='a[1]')
            axes[0].plot(t, actions[:, 2], 'b-', label='a[2]')
        elif actions.shape[1] == 2:
            axes[0].plot(t, actions[:, 0], 'g-', label='a[0]')
            axes[0].plot(t, actions[:, 1], 'b-', label='a[1]')
        axes[0].set_ylabel('Action [-1, 1]')
        axes[0].set_ylim([-1.2, 1.2])
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('RL Actions')
        
        act = data['actuators']
        axes[1].plot(t, act[:, 0], 'r-', label='Thrust')
        axes[1].plot(t, np.rad2deg(act[:, 1]), 'g-', label='Rudder [deg]')
        axes[1].plot(t, np.rad2deg(act[:, 2]), 'b-', label='Elevator [deg]')
        axes[1].set_ylabel('Actuator')
        axes[1].set_xlabel('Time [s]')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Actuators')
        
        fig.suptitle('Control History', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def _plot_error_history(self, data: Dict) -> plt.Figure:
        """绘制误差历史。"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        t = data['time']
        err = data['errors']
        
        # 获取任务特定的标签
        if self._task_visualizer:
            labels = self._task_visualizer.get_error_labels()
        else:
            labels = ['Error 1', 'Error 2', 'Error 3']
        
        # 第一项误差
        axes[0].plot(t, err[:, 0], 'r-', linewidth=1.5)
        axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[0].fill_between(t, 0, err[:, 0], alpha=0.3, color='r')
        axes[0].set_ylabel(labels[0])
        axes[0].grid(True, alpha=0.3)
        
        # 其他误差
        axes[1].plot(t, np.rad2deg(err[:, 1]), 'b-', linewidth=1.5, label=labels[1])
        axes[1].plot(t, np.rad2deg(err[:, 2]), 'g-', linewidth=1.5, label=labels[2])
        axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[1].set_ylabel('Error')
        axes[1].set_xlabel('Time [s]')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 允许任务可视化器自定义
        if self._task_visualizer:
            self._task_visualizer.customize_error_plot(list(axes), data)
        
        fig.suptitle('Tracking Errors', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def _plot_summary(
        self, 
        data: Dict,
        termination_reason: str = None,
        termination_details: Dict = None,
        is_success: bool = None,
    ) -> plt.Figure:
        """绘制摘要图表。"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        t = data['time']
        
        # 奖励
        axes[0, 0].plot(t, data['cumulative_reward'], 'g-', linewidth=2)
        axes[0, 0].fill_between(t, 0, data['cumulative_reward'], alpha=0.3, color='g')
        axes[0, 0].set_ylabel('Cumulative Reward')
        axes[0, 0].set_xlabel('Time [s]')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_title('Reward')
        
        # 速度
        speed = np.linalg.norm(data['velocity'], axis=1)
        axes[0, 1].plot(t, speed, 'b-', linewidth=1.5)
        axes[0, 1].axhline(y=np.mean(speed), color='r', linestyle='--', 
                          label=f'Mean: {np.mean(speed):.2f}')
        axes[0, 1].set_ylabel('Speed [m/s]')
        axes[0, 1].set_xlabel('Time [s]')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_title('Speed')

        # 误差分布
        # 获取任务特定的标签
        if self._task_visualizer:
            labels = self._task_visualizer.get_error_labels()
        else:
            labels = ['Error 1', 'Error 2', 'Error 3']

        # 准备误差数据：第一项保持原单位，后两项转为角度
        err_data = [
            np.abs(data['errors'][:, 0]),
            np.abs(np.rad2deg(data['errors'][:, 1])),
            np.abs(np.rad2deg(data['errors'][:, 2]))
        ]
        axes[1, 0].boxplot(err_data, labels=labels[:3])
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].set_title('Error Distribution')
        
        # 摘要
        axes[1, 1].axis('off')
        total_time = t[-1] - t[0]
        total_dist = np.sum(np.linalg.norm(np.diff(data['position'], axis=0), axis=1))
        
        if is_success is not None:
            status = "SUCCESS" if is_success else "FAILED"
            status_color = '#28a745' if is_success else '#dc3545'
        else:
            status = "UNKNOWN"
            status_color = '#6c757d'
        
        reason_str = termination_reason or "unknown"
        reason_display = reason_str.replace('_', ' ').upper()
        
        summary = (
            f"Duration:      {total_time:.1f} s\n"
            f"Steps:         {len(t)}\n"
            f"Distance:      {total_dist:.1f} m\n"
            f"Mean Speed:    {total_dist/total_time:.2f} m/s\n"
            f"Final Reward:  {data['cumulative_reward'][-1]:.2f}"
        )
        
        # 任务特定统计
        if self._task_visualizer:
            stats = self._task_visualizer.get_summary_stats(data)
            for k, v in list(stats.items())[:3]:
                summary += f"\n{k}: {v:.2f}"
        
        axes[1, 1].text(0.5, 0.98, status, transform=axes[1, 1].transAxes,
                       fontsize=16, fontweight='bold', ha='center', va='top',
                       color='white',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=status_color, edgecolor='none'))
        
        axes[1, 1].text(0.5, 0.85, f"Reason: {reason_display}", transform=axes[1, 1].transAxes,
                       fontsize=11, ha='center', va='top', color='#333333')
        
        axes[1, 1].text(0.1, 0.72, summary, transform=axes[1, 1].transAxes,
                       fontsize=11, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.8))
        
        axes[1, 1].set_title('Summary')
        
        fig.suptitle('Performance Summary', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    # =========================================================================
    # 绘图辅助方法
    # =========================================================================
    
    def _get_bounds(self, source) -> Dict:
        """
        获取边界配置。
        
        Args:
            source: 环境对象 (env) 或数据字典 (data)
        
        Returns:
            边界字典 {'x': (min, max), 'y': ..., 'z': ...}
        """
        # 从 BoundsConfig 对象获取
        bounds_config = None
        if hasattr(source, 'bounds'):  # env 对象
            bounds_config = source.bounds
        elif isinstance(source, dict):  # data 字典
            bounds_config = source.get('bounds')
        
        if bounds_config is not None:
            if hasattr(bounds_config, 'x_bounds'):
                return {
                    'x': bounds_config.x_bounds,
                    'y': bounds_config.y_bounds,
                    'z': bounds_config.z_bounds,
                }
            elif isinstance(bounds_config, dict):
                return {
                    'x': bounds_config.get('x', (-100, 100)),
                    'y': bounds_config.get('y', (-50, 50)),
                    'z': bounds_config.get('z', (-50, 0)),
                }
        
        # 回退：从地形获取（仅 env 对象）
        terrain = getattr(source, 'terrain', None) or (source.get('terrain') if isinstance(source, dict) else None)
        if terrain is not None and hasattr(terrain, 'x_min'):
            return {
                'x': (terrain.x_min, terrain.x_max),
                'y': (terrain.y_min, terrain.y_max),
                'z': (terrain.terrain_data.min(), 10),
            }
        
        # 默认边界
        return {'x': (-100, 100), 'y': (-50, 50), 'z': (-50, 0)}
    
    def _draw_ocean_cube(self, ax, bounds: Dict):
        """绘制海洋体积立方体。"""
        x0, x1 = bounds['x']
        y0, y1 = bounds['y']
        z_floor = bounds['z'][0]
        
        x, y = np.linspace(x0, x1, 10), np.linspace(y0, y1, 10)
        X, Y = np.meshgrid(x, y)
        ax.plot_surface(X, Y, np.zeros_like(X), color='#60a5fa', alpha=0.5, linewidth=0)
        
        faces = [
            [(x0, y0, z_floor), (x1, y0, z_floor), (x1, y1, z_floor), (x0, y1, z_floor)],
            [(x0, y0, 0), (x1, y0, 0), (x1, y0, z_floor), (x0, y0, z_floor)],
            [(x0, y1, 0), (x1, y1, 0), (x1, y1, z_floor), (x0, y1, z_floor)],
            [(x0, y0, 0), (x0, y1, 0), (x0, y1, z_floor), (x0, y0, z_floor)],
            [(x1, y0, 0), (x1, y1, 0), (x1, y1, z_floor), (x1, y0, z_floor)],
        ]
        for face in faces:
            ax.add_collection3d(Poly3DCollection([face], alpha=0.15, 
                               facecolor='#60a5fa', edgecolor='#3b82f6', linewidth=1))
    
    def _draw_water_surface(self, ax, bounds: Dict):
        """绘制水面。"""
        x = np.linspace(bounds['x'][0], bounds['x'][1], 10)
        y = np.linspace(bounds['y'][0], bounds['y'][1], 10)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        ax.plot_surface(X, Y, Z, color='#60a5fa', alpha=0.3, linewidth=0, zorder=100)
    
    def _draw_obstacles_3d(self, ax, obstacles, colors: Dict):
        """绘制障碍物（3D）。"""
        pattern_colors = {
            'random_walk': '#22c55e',
            'current_drift': '#0ea5e9',
            'linear': '#f97316',
            'waypoint_path': '#f97316',
            'oscillating': '#eab308',
            'static': '#7c3aed',
        }
        
        for i, obs in enumerate(obstacles):
            pattern = getattr(obs, 'movement_pattern', None)
            pattern_name = pattern.value if pattern else 'static'
            color = pattern_colors.get(pattern_name, colors['obstacle'])
            
            # 绘制球体
            u = np.linspace(0, 2*np.pi, 20)
            v = np.linspace(0, np.pi, 15)
            x = obs.position[0] + obs.radius * np.outer(np.cos(u), np.sin(v))
            y = obs.position[1] + obs.radius * np.outer(np.sin(u), np.sin(v))
            z = obs.position[2] + obs.radius * np.outer(np.ones_like(u), np.cos(v))
            ax.plot_surface(x, y, z, color=color, alpha=0.6, linewidth=0, zorder=5)
    
    def _draw_terrain_3d(self, ax, terrain, bounds: Dict):
        """绘制 3D 地形表面。"""
        try:
            step = max(1, terrain.terrain_data.shape[0] // 50)
            x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
            y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
            Z = terrain.terrain_data[::step, ::step]
            X, Y = np.meshgrid(x, y)
            
            seafloor_cmap = LinearSegmentedColormap.from_list('seafloor', 
                ['#2F2F2F', '#4A3C31', '#6B5344', '#8B7355', '#A08060'])
            
            ax.plot_surface(X, Y, Z, cmap=seafloor_cmap, alpha=0.8, 
                           linewidth=0, antialiased=True, zorder=1)
        except Exception:
            pass
    
    def _draw_terrain_contours(self, ax, terrain, bounds: Dict):
        """绘制地形深度等高线。"""
        try:
            step = max(1, terrain.terrain_data.shape[0] // 50)
            x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::step]
            y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::step]
            Z = terrain.terrain_data[::step, ::step]
            X, Y = np.meshgrid(x, y)
            
            levels = np.linspace(Z.min(), Z.max(), 10)
            depth_cmap = LinearSegmentedColormap.from_list('depth', 
                ['#1a365d', '#2c5282', '#3182ce', '#63b3ed', '#90cdf4'])
            
            cf = ax.contourf(X, Y, Z, levels=levels, cmap=depth_cmap, alpha=0.4)
            ax.contour(X, Y, Z, levels=levels, colors='#2c5282', linewidths=0.25, alpha=0.6)
            plt.colorbar(cf, ax=ax, label='Depth [m]', shrink=0.6, pad=0.02)
        except Exception:
            pass
    
    def _draw_current_field(self, ax, current, bounds: Dict):
        """绘制海流场。"""
        try:
            x_min, x_max = bounds['x']
            y_min, y_max = bounds['y']
            
            # 使用与地形相同的边界，不再扩展
            
            n_points = 35
            x = np.linspace(x_min, x_max, n_points)
            y = np.linspace(y_min, y_max, n_points)
            X, Y = np.meshgrid(x, y)
            U, V = np.zeros_like(X), np.zeros_like(Y)
            
            z_level = -20
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    pos = np.array([X[i, j], Y[i, j], z_level])
                    try:
                        if hasattr(current, 'get_velocity'):
                            vel = current.get_velocity(pos, 0)
                        elif callable(current):
                            state = np.zeros(12)
                            state[:3] = pos
                            vel = current(state)[:3]
                        else:
                            vel = np.zeros(3)
                        U[i, j] = vel[0]
                        V[i, j] = vel[1]
                    except Exception:
                        pass
            
            speed = np.sqrt(U**2 + V**2)
            max_speed = speed.max()
            
            if max_speed > 0.01:
                try:
                    strm = ax.streamplot(x, y, U.T, V.T, color=speed.T, cmap='coolwarm',
                                        density=2.0, linewidth=1.2, arrowsize=1.3)
                    plt.colorbar(strm.lines, ax=ax, label='Speed [m/s]', shrink=0.5, pad=0.02)
                except Exception:
                    skip = max(1, n_points // 10)
                    ax.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
                             U[::skip, ::skip], V[::skip, ::skip],
                             speed[::skip, ::skip], cmap='coolwarm',
                             alpha=0.8, scale=20, width=0.005)
        except Exception:
            pass
    
    def _draw_auv_model(self, ax, vehicle, color: str):
        """
        绘制逼真的 AUV 形状。
        
        包括：
        - 流线型主体（圆锥形头部 + 圆柱体中段 + 圆锥形尾部）
        - 十字形尾翼（水平舵 + 垂直舵）
        - 推进器（螺旋桨外壳）
        """
        pos = vehicle.position
        attitude = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
        
        # AUV 尺寸参数（放大用于可视化，实际尺寸约 3m）
        scale = 5.0  # 缩放因子，使 AUV 在大范围场景中可见
        length = 3.0 * scale       # 总长度（增加长宽比）
        body_radius = 0.2 * scale  # 机身半径（减小，更细长）
        nose_len = 0.8 * scale     # 头锥长度
        tail_len = 1.0 * scale     # 尾锥长度
        body_len = length - nose_len - tail_len  # 圆柱体长度
        
        # 尾翼参数（减小尺寸）
        fin_height = 0.3 * scale   # 尾翼高度
        fin_length = 0.2 * scale   # 尾翼长度（沿机身方向）
        fin_thickness = 0.03 * scale
        
        # 颜色
        body_color = '#FF8C00'  # 橙色主体
        fin_color = '#2F2F2F'   # 深灰色尾翼
        prop_color = '#1a1a1a' # 推进器颜色
        
        # 获取姿态角
        roll = attitude[0] if len(attitude) > 0 else 0
        pitch = attitude[1] if len(attitude) > 1 else 0
        yaw = attitude[2] if len(attitude) > 2 else 0
        
        # 创建旋转矩阵 (ZYX Euler)
        def create_rotation_matrix(roll, pitch, yaw):
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                           [np.sin(yaw), np.cos(yaw), 0],
                           [0, 0, 1]])
            Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                           [0, 1, 0],
                           [-np.sin(pitch), 0, np.cos(pitch)]])
            Rx = np.array([[1, 0, 0],
                           [0, np.cos(roll), -np.sin(roll)],
                           [0, np.sin(roll), np.cos(roll)]])
            return Rz @ Ry @ Rx
        
        R = create_rotation_matrix(roll, pitch, yaw)
        
        def transform_points(points):
            """将局部坐标变换到世界坐标。"""
            points = np.asarray(points)
            return (R @ points.T).T + pos
        
        n_theta = 16  # 圆周分割数
        theta = np.linspace(0, 2*np.pi, n_theta)
        
        # ====================== 1. 绘制头锥 ======================
        # 头锥从前端尖端到圆柱体前端（半径从小到大）
        nose_x = np.linspace(length/2, length/2 - nose_len, 8)
        # 前端（x 大）半径小，后端（x 小，接近机身）半径大
        nose_r = body_radius * (length/2 - nose_x) / nose_len
        nose_r[0] = 0.01 * scale  # 尖端微小半径避免奇点
        
        for i in range(len(nose_x) - 1):
            x1, x2 = nose_x[i], nose_x[i+1]
            r1, r2 = nose_r[i], nose_r[i+1]
            
            verts = []
            for j in range(n_theta):
                j_next = (j + 1) % n_theta
                p1 = [x1, r1 * np.cos(theta[j]), r1 * np.sin(theta[j])]
                p2 = [x1, r1 * np.cos(theta[j_next]), r1 * np.sin(theta[j_next])]
                p3 = [x2, r2 * np.cos(theta[j_next]), r2 * np.sin(theta[j_next])]
                p4 = [x2, r2 * np.cos(theta[j]), r2 * np.sin(theta[j])]
                verts.append(transform_points([p1, p2, p3, p4]))
            
            pc = Poly3DCollection(verts, alpha=1.0, facecolor=body_color,
                                 edgecolor='none', linewidth=0, zorder=100)
            ax.add_collection3d(pc)
        
        # ====================== 2. 绘制圆柱体主体 ======================
        body_start = length/2 - nose_len
        body_end = -length/2 + tail_len
        body_x = np.linspace(body_start, body_end, 10)
        
        for i in range(len(body_x) - 1):
            x1, x2 = body_x[i], body_x[i+1]
            
            verts = []
            for j in range(n_theta):
                j_next = (j + 1) % n_theta
                p1 = [x1, body_radius * np.cos(theta[j]), body_radius * np.sin(theta[j])]
                p2 = [x1, body_radius * np.cos(theta[j_next]), body_radius * np.sin(theta[j_next])]
                p3 = [x2, body_radius * np.cos(theta[j_next]), body_radius * np.sin(theta[j_next])]
                p4 = [x2, body_radius * np.cos(theta[j]), body_radius * np.sin(theta[j])]
                verts.append(transform_points([p1, p2, p3, p4]))
            
            pc = Poly3DCollection(verts, alpha=1.0, facecolor=body_color,
                                 edgecolor='none', linewidth=0, zorder=100)
            ax.add_collection3d(pc)
        
        # ====================== 3. 绘制尾锥 ======================
        # 尾锥从机身后端到尾端（半径从大到小）
        tail_x = np.linspace(body_end, -length/2, 8)
        # 前端（x 大，接近机身）半径大，后端（x 小）半径小
        tail_r = body_radius * (tail_x - (-length/2)) / tail_len
        tail_r[-1] = 0.15 * scale  # 尾端留出推进器空间（稍大一点）
        
        for i in range(len(tail_x) - 1):
            x1, x2 = tail_x[i], tail_x[i+1]
            r1, r2 = tail_r[i], tail_r[i+1]
            
            verts = []
            for j in range(n_theta):
                j_next = (j + 1) % n_theta
                p1 = [x1, r1 * np.cos(theta[j]), r1 * np.sin(theta[j])]
                p2 = [x1, r1 * np.cos(theta[j_next]), r1 * np.sin(theta[j_next])]
                p3 = [x2, r2 * np.cos(theta[j_next]), r2 * np.sin(theta[j_next])]
                p4 = [x2, r2 * np.cos(theta[j]), r2 * np.sin(theta[j])]
                verts.append(transform_points([p1, p2, p3, p4]))
            
            pc = Poly3DCollection(verts, alpha=1.0, facecolor=body_color,
                                 edgecolor='none', linewidth=0, zorder=100)
            ax.add_collection3d(pc)
        
        # ====================== 4. 绘制十字形尾翼 ======================
        fin_start_x = body_end + 0.1  # 尾翼起始位置
        fin_end_x = fin_start_x - fin_length
        
        # 垂直尾翼（上下）
        for z_sign in [1, -1]:
            verts = [
                [fin_start_x, 0, z_sign * body_radius * 0.8],
                [fin_end_x, 0, z_sign * body_radius * 0.6],
                [fin_end_x, 0, z_sign * (body_radius * 0.6 + fin_height * 0.8)],
                [fin_start_x, 0, z_sign * (body_radius * 0.8 + fin_height)],
            ]
            verts = transform_points(verts)
            pc = Poly3DCollection([verts], alpha=1.0, facecolor=fin_color,
                                 edgecolor='#1a1a1a', linewidth=0.5, zorder=100)
            ax.add_collection3d(pc)
        
        # 水平尾翼（左右）
        for y_sign in [1, -1]:
            verts = [
                [fin_start_x, y_sign * body_radius * 0.8, 0],
                [fin_end_x, y_sign * body_radius * 0.6, 0],
                [fin_end_x, y_sign * (body_radius * 0.6 + fin_height * 0.8), 0],
                [fin_start_x, y_sign * (body_radius * 0.8 + fin_height), 0],
            ]
            verts = transform_points(verts)
            pc = Poly3DCollection([verts], alpha=1.0, facecolor=fin_color,
                                 edgecolor='#1a1a1a', linewidth=0.5, zorder=100)
            ax.add_collection3d(pc)
        
        # ====================== 5. 绘制推进器 ======================
        prop_x = -length/2 - 0.1
        prop_r = 0.15
        prop_len = 0.2
        
        prop_theta = np.linspace(0, 2*np.pi, 12)
        for j in range(len(prop_theta) - 1):
            p1 = [prop_x, prop_r * np.cos(prop_theta[j]), prop_r * np.sin(prop_theta[j])]
            p2 = [prop_x, prop_r * np.cos(prop_theta[j+1]), prop_r * np.sin(prop_theta[j+1])]
            p3 = [prop_x - prop_len, prop_r * np.cos(prop_theta[j+1]), prop_r * np.sin(prop_theta[j+1])]
            p4 = [prop_x - prop_len, prop_r * np.cos(prop_theta[j]), prop_r * np.sin(prop_theta[j])]
            verts = transform_points([p1, p2, p3, p4])
            pc = Poly3DCollection([verts], alpha=1.0, facecolor=prop_color,
                                 edgecolor='none', linewidth=0, zorder=100)
            ax.add_collection3d(pc)
        
        # 绘制中心点标记
        ax.scatter(*pos, c='white', s=50, marker='o', zorder=101, 
                  edgecolors='black', linewidths=0.5, label='AUV')
    
    # =========================================================================
    # 公共接口
    # =========================================================================
    
    def update(self, env, action: np.ndarray = None):
        """更新历史数据。"""
        self._get_task_visualizer(env)  # 确保可视化器已初始化
        self.history.update(env, action if action is not None else np.zeros(3))
    
    def reset(self):
        """重置历史数据。"""
        self.history.reset()
        self._task_visualizer = None
    
    def close(self):
        """关闭所有图形。"""
        plt.close('all')


# =============================================================================
# 便捷函数
# =============================================================================

def plot_environment(env, save_path: Optional[str] = None, **kwargs) -> plt.Figure:
    """快速可视化环境。"""
    return AUVVisualizer().plot_initial_state(env, save_path=save_path, **kwargs)


def create_visualizer(**kwargs) -> AUVVisualizer:
    """创建可视化器实例。"""
    return AUVVisualizer(**kwargs)

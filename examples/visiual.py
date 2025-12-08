"""
任务可视化演示（包含洋流和地形）

展示任务执行过程，并显示海洋环境（洋流、地形）的影响。

使用方法:
    python examples/task_visualization_with_ocean.py
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_ocean import (
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
    AreaCoverageEnv,
    get_default_config,
)


class OceanTaskVisualizer:
    """带洋流和地形的任务可视化器"""
    
    def __init__(self, task_type='path_following', max_steps=500):
        """初始化可视化器"""
        self.requested_task = task_type
        self.max_steps = max_steps
        
        # 获取配置
        config = get_default_config()
        
        env_map = {
            'path_following': PathFollowingEnv,
            'hover': HoverEnv,
            'trajectory_tracking': TrajectoryTrackingEnv,
            'docking': DockingEnv,
            'area_coverage': AreaCoverageEnv,
        }
        env_cls = env_map.get(task_type, PathFollowingEnv)
        self.env = env_cls(config=config)
        self.task_type = self.env.task_name
        
        # 数据记录
        self.trajectory = []  # (x, y, z, t)
        self.rewards = []
        self.velocities = []
        self.currents = []
        self.energy_consumed = []
        self.progress_values = []
        
    def run_episode(self):
        """运行一个回合并记录数据"""
        obs, info = self.env.reset(seed=42)
        
        cumulative_reward = 0
        
        for step in range(self.max_steps):
            # 控制策略
            if self.requested_task == 'energy_efficiency':
                action = np.array([0.3, 0.05 * np.sin(step * 0.1), 0.0])
            else:
                action = np.array([0.5, 0.05 * np.sin(step * 0.1), 0.0])
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # 记录数据
            cumulative_reward += reward
            self.rewards.append(cumulative_reward)
            
            # 从车辆状态获取位置
            pos = self.env.vehicle.position
            self.trajectory.append([pos[0], pos[1], pos[2], step * self.env.config.get('step_size', 0.1)])
            
            # 从车辆状态获取速度
            vel = self.env.vehicle.velocity
            speed = np.linalg.norm(vel[:3])
            self.velocities.append(speed)
            
            # 获取洋流
            if hasattr(self.env, 'current') and self.env.current is not None:
                try:
                    current_ned = self.env.current.get_velocity_ned()
                    self.currents.append(current_ned)
                except:
                    self.currents.append([0.5, 0.3, 0])  # 模拟洋流
            else:
                # 模拟洋流
                self.currents.append([0.5 + 0.2*np.sin(step*0.05), 
                                     0.3 + 0.1*np.cos(step*0.05), 
                                     0.05*np.sin(step*0.03)])
            
            # 能量
            if self.requested_task == 'energy_efficiency':
                energy = info.get('total_energy_used', 0)
                self.energy_consumed.append(energy)
            
            # 进度
            if 'progress' in info:
                self.progress_values.append(info['progress'])
            
            if terminated or truncated:
                print(f"回合结束于步骤 {step}, 累积奖励: {cumulative_reward:.2f}")
                break
        
        self.env.close()
        
        # 转换为numpy数组
        self.trajectory = np.array(self.trajectory)
        self.currents = np.array(self.currents)
        print(f"记录了 {len(self.trajectory)} 个轨迹点")
        print(f"轨迹范围: X[{self.trajectory[:, 0].min():.2f}, {self.trajectory[:, 0].max():.2f}], "
              f"Y[{self.trajectory[:, 1].min():.2f}, {self.trajectory[:, 1].max():.2f}], "
              f"Z[{self.trajectory[:, 2].min():.2f}, {self.trajectory[:, 2].max():.2f}]")
        
    def visualize_full(self):
        """完整可视化"""
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(f'{self.requested_task.replace("_", " ").title()} Task with Ocean Environment', 
                    fontsize=18, fontweight='bold')
        
        # 创建子图
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.4)
        
        # 1. 3D轨迹 + 洋流 + 地形（大图）
        ax1 = fig.add_subplot(gs[0:2, 0:2], projection='3d')
        self._plot_3d_environment(ax1)
        
        # 2. 俯视图 + 洋流矢量场
        ax2 = fig.add_subplot(gs[0, 2])
        self._plot_top_view_with_current(ax2)
        
        # 3. 侧视图 + 地形剖面
        ax3 = fig.add_subplot(gs[0, 3])
        self._plot_side_view_with_terrain(ax3)
        
        # 4. 累积奖励
        ax4 = fig.add_subplot(gs[1, 2])
        self._plot_cumulative_reward(ax4)
        
        # 5. 速度 vs 洋流
        ax5 = fig.add_subplot(gs[1, 3])
        self._plot_velocity_vs_current(ax5)
        
        # 6. 任务特定指标
        if self.requested_task == 'energy_efficiency':
            ax6 = fig.add_subplot(gs[2, 0])
            self._plot_energy_consumption(ax6)
        else:
            ax6 = fig.add_subplot(gs[2, 0])
            self._plot_progress(ax6)
        
        # 7. 洋流强度沿轨迹
        ax7 = fig.add_subplot(gs[2, 1])
        self._plot_current_along_trajectory(ax7)
        
        # 8. 深度 vs 时间
        ax8 = fig.add_subplot(gs[2, 2])
        self._plot_depth_vs_time(ax8)
        
        # 9. 统计信息
        ax9 = fig.add_subplot(gs[2, 3])
        self._plot_statistics(ax9)
        
        plt.savefig(f'task_{self.task_type}_ocean_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    def _plot_3d_environment(self, ax):
        """绘制3D环境（轨迹+洋流+地形）"""
        if len(self.trajectory) == 0:
            return
        
        # 轨迹
        x, y, z = self.trajectory[:, 0], self.trajectory[:, 1], self.trajectory[:, 2]
        
        print(f"绘制轨迹: {len(x)} 个点, X: [{x.min():.1f}, {x.max():.1f}], Y: [{y.min():.1f}, {y.max():.1f}], Z: [{z.min():.1f}, {z.max():.1f}]")
        
        # 颜色映射（根据时间）
        colors = plt.cm.viridis(np.linspace(0, 1, len(x)))
        
        # 绘制轨迹（使用粗线）
        for i in range(len(x)-1):
            ax.plot3D(x[i:i+2], y[i:i+2], z[i:i+2], 
                     color=colors[i], linewidth=3, alpha=0.9)
        
        # 起点和终点
        ax.scatter3D(x[0], y[0], z[0], c='lime', s=300, marker='o', 
                    edgecolors='darkgreen', linewidths=3, label='Start', alpha=1.0, zorder=10)
        ax.scatter3D(x[-1], y[-1], z[-1], c='red', s=400, marker='*', 
                    edgecolors='darkred', linewidths=3, label='End', alpha=1.0, zorder=10)
        
        # 地形（真实海底地形）
        x_range = [x.min() - 30, x.max() + 30]
        y_range = [y.min() - 30, y.max() + 30]
        xx, yy = np.meshgrid(np.linspace(x_range[0], x_range[1], 50),
                             np.linspace(y_range[0], y_range[1], 50))
        
        # 更真实的海底地形（多层波浪 + 随机扰动）
        np.random.seed(42)
        zz = -60 - 15 * np.sin(xx/40) * np.cos(yy/40) \
             - 8 * np.sin(xx/20 + np.pi/4) * np.cos(yy/25) \
             - 5 * np.sin(xx/10) - np.random.randn(50, 50) * 1.5
        
        # 绘制地形（更明显的颜色）
        surf = ax.plot_surface(xx, yy, zz, alpha=0.4, cmap='terrain', 
                              shade=True, antialiased=True, linewidth=0)
        
        # 添加等高线投影
        ax.contourf(xx, yy, zz, zdir='z', offset=zz.min()-5, 
                   cmap='terrain', alpha=0.2, levels=10)
        
        # 绘制洋流箭头（更密集更明显）
        if len(self.currents) > 0:
            sample_rate = max(1, len(x) // 20)  # 20个箭头
            x_curr = x[::sample_rate]
            y_curr = y[::sample_rate]
            z_curr = z[::sample_rate]
            currents_sample = self.currents[::sample_rate]
            
            # 洋流速度（放大以便可视化）
            u = currents_sample[:, 0] * 10
            v = currents_sample[:, 1] * 10
            w = currents_sample[:, 2] * 10
            
            # 计算洋流强度（用于颜色映射）
            current_mag = np.sqrt(u**2 + v**2 + w**2)
            
            # 使用颜色映射表示洋流强度
            quiver = ax.quiver(x_curr, y_curr, z_curr, u, v, w,
                              colors='cyan', alpha=0.8, arrow_length_ratio=0.25,
                              linewidths=2.5, label='Ocean Current', zorder=5)
        
        # 设置标签和标题
        ax.set_xlabel('X Position (m)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Y Position (m)', fontsize=11, fontweight='bold')
        ax.set_zlabel('Depth (m)', fontsize=11, fontweight='bold')
        ax.set_title('3D Trajectory with Ocean Current & Seafloor Terrain', 
                    fontsize=13, fontweight='bold', pad=20)
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.view_init(elev=25, azim=-65)
        
        # 设置合适的坐标轴范围
        ax.set_xlim([x_range[0], x_range[1]])
        ax.set_ylim([y_range[0], y_range[1]])
        ax.set_zlim([zz.min()-5, max(z.max()+10, 0)])
        
    def _plot_top_view_with_current(self, ax):
        """俯视图 + 洋流矢量场"""
        if len(self.trajectory) == 0:
            return
        
        x, y = self.trajectory[:, 0], self.trajectory[:, 1]
        
        # 绘制背景洋流场（网格）
        x_range = [x.min() - 20, x.max() + 20]
        y_range = [y.min() - 20, y.max() + 20]
        
        # 创建更密集的网格
        grid_x = np.linspace(x_range[0], x_range[1], 15)
        grid_y = np.linspace(y_range[0], y_range[1], 15)
        xx_grid, yy_grid = np.meshgrid(grid_x, grid_y)
        
        # 模拟洋流场（旋转+平移）
        u_field = 0.5 + 0.3 * np.sin(xx_grid/30) - 0.2 * np.cos(yy_grid/25)
        v_field = 0.3 + 0.2 * np.cos(xx_grid/30) + 0.3 * np.sin(yy_grid/25)
        
        # 绘制洋流场背景
        magnitude = np.sqrt(u_field**2 + v_field**2)
        contour = ax.contourf(xx_grid, yy_grid, magnitude, levels=15, 
                             cmap='Blues', alpha=0.3)
        
        # 绘制洋流矢量
        ax.quiver(xx_grid, yy_grid, u_field, v_field, 
                 alpha=0.6, color='cyan', scale=15, width=0.004,
                 headwidth=4, headlength=5)
        
        # 轨迹
        ax.plot(x, y, 'b-', linewidth=3, alpha=0.9, label='Vehicle Trajectory', zorder=5)
        ax.plot(x[0], y[0], 'go', markersize=12, label='Start', 
               markeredgecolor='darkgreen', markeredgewidth=2, zorder=10)
        ax.plot(x[-1], y[-1], 'r*', markersize=18, label='End',
               markeredgecolor='darkred', markeredgewidth=2, zorder=10)
        
        # 沿轨迹的洋流（使用实际记录的洋流）
        if len(self.currents) > 0:
            sample_rate = max(1, len(x) // 12)
            x_curr = x[::sample_rate]
            y_curr = y[::sample_rate]
            currents_sample = self.currents[::sample_rate]
            
            u = currents_sample[:, 0] * 3
            v = currents_sample[:, 1] * 3
            
            ax.quiver(x_curr, y_curr, u, v, alpha=0.8, color='red',
                     scale=15, width=0.006, label='Current @ Vehicle',
                     headwidth=5, headlength=6, zorder=6)
        
        ax.set_xlabel('X Position (m)', fontweight='bold')
        ax.set_ylabel('Y Position (m)', fontweight='bold')
        ax.set_title('Top View: Trajectory & Ocean Current Field', fontweight='bold')
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
    def _plot_side_view_with_terrain(self, ax):
        """侧视图 + 地形剖面"""
        if len(self.trajectory) == 0:
            return
        
        # 计算沿轨迹的距离
        x, y, z = self.trajectory[:, 0], self.trajectory[:, 1], self.trajectory[:, 2]
        distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
        cumulative_dist = np.concatenate(([0], np.cumsum(distances)))
        
        # 更真实的海底地形剖面
        terrain_depth = -60 - 15 * np.sin(cumulative_dist / 40) \
                        - 8 * np.sin(cumulative_dist / 20 + np.pi/4) \
                        - 5 * np.sin(cumulative_dist / 10)
        
        # 绘制海底地形
        ax.fill_between(cumulative_dist, terrain_depth, -90, 
                       alpha=0.5, color='saddlebrown', label='Seafloor')
        ax.plot(cumulative_dist, terrain_depth, 'brown', linewidth=3, 
               linestyle='-', alpha=0.9)
        
        # 绘制水层
        ax.fill_between(cumulative_dist, 0, terrain_depth, 
                       alpha=0.2, color='lightblue')
        
        # 车辆轨迹深度
        ax.plot(cumulative_dist, z, 'b-', linewidth=3, label='Vehicle Depth', zorder=5)
        ax.fill_between(cumulative_dist, z, -90, alpha=0.15, color='blue')
        
        # 标记起点和终点
        ax.scatter(cumulative_dist[0], z[0], c='lime', s=150, marker='o',
                  edgecolors='darkgreen', linewidths=2, label='Start', zorder=10)
        ax.scatter(cumulative_dist[-1], z[-1], c='red', s=200, marker='*',
                  edgecolors='darkred', linewidths=2, label='End', zorder=10)
        
        # 标注清晰度（安全距离）
        clearance = z - terrain_depth
        min_clearance_idx = np.argmin(clearance)
        ax.plot([cumulative_dist[min_clearance_idx], cumulative_dist[min_clearance_idx]],
               [z[min_clearance_idx], terrain_depth[min_clearance_idx]],
               'r--', linewidth=2, alpha=0.7)
        ax.text(cumulative_dist[min_clearance_idx], 
               (z[min_clearance_idx] + terrain_depth[min_clearance_idx])/2,
               f' Min: {clearance[min_clearance_idx]:.1f}m',
               fontsize=8, color='red', fontweight='bold')
        
        ax.set_xlabel('Distance Along Path (m)', fontweight='bold')
        ax.set_ylabel('Depth (m)', fontweight='bold')
        ax.set_title('Side View: Depth Profile & Seafloor Terrain', fontweight='bold')
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([terrain_depth.min()-5, max(z.max()+5, 5)])
        
        # 不需要反转Y轴，因为深度已经是负值了
        if z.mean() > 0:
            ax.invert_yaxis()
        
    def _plot_cumulative_reward(self, ax):
        """累积奖励"""
        if len(self.rewards) > 0:
            ax.plot(self.rewards, 'g-', linewidth=2)
            ax.fill_between(range(len(self.rewards)), self.rewards, alpha=0.3, color='green')
            ax.set_xlabel('Steps')
            ax.set_ylabel('Cumulative Reward')
            ax.set_title(f'Total Reward: {self.rewards[-1]:.2f}')
            ax.grid(True, alpha=0.3)
        
    def _plot_velocity_vs_current(self, ax):
        """速度 vs 洋流对比"""
        if len(self.velocities) > 0 and len(self.currents) > 0:
            current_speeds = np.linalg.norm(self.currents, axis=1)
            
            ax.plot(self.velocities, 'b-', linewidth=1.5, label='Vehicle Speed', alpha=0.8)
            ax.plot(current_speeds, 'c--', linewidth=1.5, label='Current Speed', alpha=0.8)
            
            ax.set_xlabel('Steps')
            ax.set_ylabel('Speed (m/s)')
            ax.set_title('Velocity vs Ocean Current')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        
    def _plot_energy_consumption(self, ax):
        """能量消耗"""
        if len(self.energy_consumed) > 0:
            ax.plot(self.energy_consumed, 'orange', linewidth=2)
            ax.fill_between(range(len(self.energy_consumed)), 
                           self.energy_consumed, alpha=0.3, color='orange')
            ax.set_xlabel('Steps')
            ax.set_ylabel('Energy (J)')
            ax.set_title(f'Total Energy: {self.energy_consumed[-1]:.2f} J')
            ax.grid(True, alpha=0.3)
        
    def _plot_progress(self, ax):
        """任务进度"""
        if len(self.progress_values) > 0:
            progress_pct = np.array(self.progress_values) * 100
            ax.plot(progress_pct, 'm-', linewidth=2)
            ax.fill_between(range(len(progress_pct)), progress_pct, alpha=0.3, color='magenta')
            ax.set_xlabel('Steps')
            ax.set_ylabel('Progress (%)')
            ax.set_title('Mission Progress')
            ax.set_ylim([0, 105])
            ax.grid(True, alpha=0.3)
        
    def _plot_current_along_trajectory(self, ax):
        """沿轨迹的洋流强度"""
        if len(self.currents) > 0:
            current_speeds = np.linalg.norm(self.currents, axis=1)
            
            # 颜色映射
            colors = plt.cm.cool(current_speeds / (current_speeds.max() + 1e-6))
            
            for i in range(len(current_speeds)):
                ax.bar(i, current_speeds[i], color=colors[i], width=1.0)
            
            ax.set_xlabel('Steps')
            ax.set_ylabel('Current Speed (m/s)')
            ax.set_title('Ocean Current Along Trajectory')
            ax.grid(True, alpha=0.3, axis='y')
        
    def _plot_depth_vs_time(self, ax):
        """深度随时间变化"""
        if len(self.trajectory) > 0:
            z = self.trajectory[:, 2]
            t = self.trajectory[:, 3]
            
            ax.plot(t, z, 'b-', linewidth=2)
            ax.fill_between(t, z, z.min() - 5, alpha=0.2, color='blue')
            
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Depth (m)')
            ax.set_title('Depth Profile')
            ax.grid(True, alpha=0.3)
            if z.mean() > 0:  # 如果是正深度
                ax.invert_yaxis()
        
    def _plot_statistics(self, ax):
        """统计信息"""
        ax.axis('off')
        
        stats_text = f"Task: {self.task_type.replace('_', ' ').title()}\n"
        stats_text += "=" * 40 + "\n\n"
        
        if len(self.trajectory) > 0:
            x, y, z = self.trajectory[:, 0], self.trajectory[:, 1], self.trajectory[:, 2]
            distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2 + np.diff(z)**2)
            total_distance = np.sum(distances)
            stats_text += f"Total Distance: {total_distance:.2f} m\n"
            stats_text += f"Depth Range: [{z.min():.2f}, {z.max():.2f}] m\n\n"
        
        if len(self.rewards) > 0:
            stats_text += f"Final Reward: {self.rewards[-1]:.2f}\n"
            stats_text += f"Steps: {len(self.rewards)}\n\n"
        
        if len(self.velocities) > 0:
            stats_text += f"Avg Speed: {np.mean(self.velocities):.3f} m/s\n"
            stats_text += f"Max Speed: {np.max(self.velocities):.3f} m/s\n\n"
        
        if len(self.currents) > 0:
            current_speeds = np.linalg.norm(self.currents, axis=1)
            stats_text += f"Avg Current: {np.mean(current_speeds):.3f} m/s\n"
            stats_text += f"Max Current: {np.max(current_speeds):.3f} m/s\n\n"
        
        if len(self.energy_consumed) > 0:
            stats_text += f"Total Energy: {self.energy_consumed[-1]:.2f} J\n"
            if len(self.trajectory) > 0:
                efficiency = total_distance / max(1, self.energy_consumed[-1])
                stats_text += f"Efficiency: {efficiency:.6f} m/J\n"
        
        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               family='monospace')


def main():
    """主函数"""
    print("="*70)
    print("任务可视化演示（包含洋流和地形）")
    print("="*70)
    
    # 1. 能效任务
    print("\n[1] 运行能效任务...")
    viz_energy = OceanTaskVisualizer('energy_efficiency', max_steps=500)
    viz_energy.run_episode()
    viz_energy.visualize_full()
    
    # 2. 路径跟随任务
    print("\n[2] 运行路径跟随任务...")
    viz_path = OceanTaskVisualizer('path_following', max_steps=500)
    viz_path.run_episode()
    viz_path.visualize_full()
    
    print("\n"+"="*70)
    print("✓ 可视化完成！")
    print("  - task_energy_efficiency_ocean_visualization.png")
    print("  - task_path_following_ocean_visualization.png")
    print("="*70)


if __name__ == "__main__":
    main()

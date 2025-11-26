"""
任务可视化演示

展示不同任务的执行过程和关键指标的实时可视化。
包括能效任务、路径跟随任务和障碍物避障任务。

使用方法:
    python examples/task_visualization_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import gymnasium as gym
from collections import deque
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_ocean import AUVEnv, get_default_config


class TaskVisualizer:
    """任务可视化器"""
    
    def __init__(self, task_type='energy_efficiency', max_steps=500):
        """
        初始化可视化器
        
        Args:
            task_type: 任务类型 ('energy_efficiency', 'path_following', 'obstacle_avoidance')
            max_steps: 最大步数
        """
        self.task_type = task_type
        self.max_steps = max_steps
        
        # 获取默认配置
        config = get_default_config()
        
        # 创建环境
        if task_type == 'energy_efficiency':
            self.env = AUVEnv(config=config, task_type='energy_efficiency', scenario='energy_efficient')
        elif task_type == 'path_following':
            self.env = AUVEnv(config=config, task_type='path_following', scenario='beginner')
        elif task_type == 'obstacle_avoidance':
            self.env = AUVEnv(config=config, task_type='obstacle_avoidance', scenario='intermediate')
        else:
            raise ValueError(f"未知任务类型: {task_type}")
        
        # 数据记录
        self.steps = []
        self.rewards = []
        self.cumulative_rewards = []
        self.positions_x = []
        self.positions_y = []
        self.positions_z = []
        self.velocities = []
        self.energy_consumed = []
        self.progress_values = []
        self.current_velocities = []  # 记录洋流速度
        
        # 创建图形
        self.setup_plots()
        
    def setup_plots(self):
        """设置绘图布局"""
        if self.task_type == 'energy_efficiency':
            self.fig = plt.figure(figsize=(18, 10))
            self.fig.suptitle('Energy Efficiency Task with Ocean Environment', fontsize=16, fontweight='bold')
        else:
            self.fig = plt.figure(figsize=(18, 10))
            self.fig.suptitle(f'{self.task_type.replace("_", " ").title()} Task with Ocean Environment', 
                            fontsize=16, fontweight='bold')
        
    def run_episode(self):
        """运行一个回合并记录数据"""
        obs, info = self.env.reset(seed=42)
        
        cumulative_reward = 0
        
        for step in range(self.max_steps):
            # 简单控制策略
            if self.task_type == 'energy_efficiency':
                # 能效任务：使用较低的推力
                action = np.array([0.3, 0.05 * np.sin(step * 0.1), 0.0])
            elif self.task_type == 'path_following':
                # 路径跟随：中等推力
                action = np.array([0.5, 0.05 * np.sin(step * 0.1), 0.0])
            else:
                # 障碍物避障：使用环境的动作空间
                action = self.env.action_space.sample() * 0.5
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # 记录数据
            self.steps.append(step)
            self.rewards.append(reward)
            cumulative_reward += reward
            self.cumulative_rewards.append(cumulative_reward)
            
            # 从info中提取位置和速度信息
            if 'position' in info:
                pos = info['position']
                self.positions_x.append(pos[0])
                self.positions_y.append(pos[1])
                self.positions_z.append(pos[2] if len(pos) > 2 else 0)
            else:
                self.positions_x.append(0)
                self.positions_y.append(0)
                self.positions_z.append(0)
            
            if 'velocity' in info:
                vel = info['velocity']
                speed = np.linalg.norm(vel[:2])  # xy平面速度
                self.velocities.append(speed)
            else:
                self.velocities.append(0)
            
            # 记录洋流信息
            if 'ocean_current' in info:
                current = info['ocean_current']
                current_speed = np.linalg.norm(current[:2])
                self.current_velocities.append(current_speed)
            else:
                self.current_velocities.append(0)
            
            # 任务特定数据
            if self.task_type == 'energy_efficiency':
                energy = info.get('total_energy_used', 0)
                self.energy_consumed.append(energy)
            
            if 'progress' in info:
                self.progress_values.append(info['progress'])
            else:
                self.progress_values.append(0)
            
            if terminated or truncated:
                print(f"回合结束于步骤 {step}")
                print(f"原因: {'成功完成' if terminated else '截断'}")
                break
        
        self.env.close()
        
    def visualize(self):
        """可视化数据"""
        # 创建子图网格
        gs = self.fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # 1. 3D轨迹图 + 环境信息（占据两列）
        ax1 = self.fig.add_subplot(gs[0:2, 0:2], projection='3d')
        self._plot_3d_trajectory_with_environment(ax1)
        
        # 2. 奖励曲线
        ax2 = axes[1]
        ax2.plot(self.steps, self.rewards, 'g-', linewidth=1.5, alpha=0.7)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel('步数')
        ax2.set_ylabel('即时奖励')
        ax2.set_title('即时奖励变化')
        ax2.grid(True, alpha=0.3)
        
        # 3. 累积奖励
        ax3 = axes[2]
        ax3.plot(self.steps, self.cumulative_rewards, 'b-', linewidth=2)
        ax3.set_xlabel('步数')
        ax3.set_ylabel('累积奖励')
        ax3.set_title(f'累积奖励 (总计: {self.cumulative_rewards[-1]:.2f})')
        ax3.grid(True, alpha=0.3)
        
        # 4. 速度曲线
        ax4 = axes[3]
        ax4.plot(self.steps, self.velocities, 'r-', linewidth=1.5)
        ax4.set_xlabel('步数')
        ax4.set_ylabel('速度 (m/s)')
        ax4.set_title('速度变化')
        ax4.grid(True, alpha=0.3)
        
        # 5. 任务特定指标
        ax5 = axes[4]
        if self.task_type == 'energy_efficiency':
            ax5.plot(self.steps, self.energy_consumed, 'orange', linewidth=2)
            ax5.set_xlabel('步数')
            ax5.set_ylabel('能量消耗 (J)')
            ax5.set_title(f'累积能量消耗 (总计: {self.energy_consumed[-1]:.2f} J)')
        else:
            ax5.plot(self.steps, self.progress_values, 'm-', linewidth=2)
            ax5.set_xlabel('步数')
            ax5.set_ylabel('进度')
            ax5.set_title('任务进度')
        ax5.grid(True, alpha=0.3)
        
        # 6. 综合指标
        ax6 = axes[5]
        ax6.axis('off')
        
        # 统计信息
        stats_text = [
            f"任务类型: {self.task_type.replace('_', ' ').title()}",
            f"总步数: {len(self.steps)}",
            f"最终累积奖励: {self.cumulative_rewards[-1]:.2f}",
            f"平均每步奖励: {np.mean(self.rewards):.4f}",
            f"最大即时奖励: {np.max(self.rewards):.4f}",
            f"最小即时奖励: {np.min(self.rewards):.4f}",
            f"",
            f"平均速度: {np.mean(self.velocities):.2f} m/s",
            f"最大速度: {np.max(self.velocities):.2f} m/s",
        ]
        
        if self.task_type == 'energy_efficiency':
            stats_text.extend([
                f"",
                f"总能量消耗: {self.energy_consumed[-1]:.2f} J",
                f"能效比: {self.progress_values[-1] / max(1, self.energy_consumed[-1]):.6f}",
            ])
        
        if self.progress_values:
            stats_text.append(f"最终进度: {self.progress_values[-1]:.2%}")
        
        stats_str = '\n'.join(stats_text)
        ax6.text(0.1, 0.9, stats_str, transform=ax6.transAxes,
                fontsize=11, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                family='monospace')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f'task_{self.task_type}_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()


def compare_tasks():
    """比较不同任务的性能"""
    tasks = ['energy_efficiency', 'path_following']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('任务对比分析', fontsize=16, fontweight='bold')
    
    task_data = {}
    config = get_default_config()
    
    for task_type in tasks:
        print(f"\n运行 {task_type} 任务...")
        
        # 创建环境
        if task_type == 'energy_efficiency':
            env = AUVEnv(config=config, task_type='energy_efficiency', scenario='energy_efficient')
        else:
            env = AUVEnv(config=config, task_type='path_following', scenario='beginner')
        
        obs, info = env.reset(seed=42)
        
        rewards = []
        positions_x = []
        positions_y = []
        
        for step in range(300):
            if task_type == 'energy_efficiency':
                action = np.array([0.3, 0.05 * np.sin(step * 0.1), 0.0])
            else:
                action = np.array([0.5, 0.05 * np.sin(step * 0.1), 0.0])
            
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            
            if 'position' in info:
                pos = info['position']
                positions_x.append(pos[0])
                positions_y.append(pos[1])
            
            if terminated or truncated:
                break
        
        env.close()
        
        task_data[task_type] = {
            'rewards': rewards,
            'positions_x': positions_x,
            'positions_y': positions_y,
            'cumulative_reward': np.sum(rewards)
        }
        
        print(f"  完成 {len(rewards)} 步")
        print(f"  累积奖励: {task_data[task_type]['cumulative_reward']:.2f}")
    
    # 绘制对比图
    colors = {'energy_efficiency': 'orange', 'path_following': 'blue'}
    labels = {'energy_efficiency': '能效任务', 'path_following': '路径跟随任务'}
    
    # 1. 轨迹对比
    ax1 = axes[0, 0]
    for task_type in tasks:
        data = task_data[task_type]
        ax1.plot(data['positions_x'], data['positions_y'], 
                color=colors[task_type], linewidth=2, 
                alpha=0.7, label=labels[task_type])
    ax1.set_xlabel('X 位置 (m)')
    ax1.set_ylabel('Y 位置 (m)')
    ax1.set_title('轨迹对比')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    
    # 2. 即时奖励对比
    ax2 = axes[0, 1]
    for task_type in tasks:
        data = task_data[task_type]
        steps = range(len(data['rewards']))
        ax2.plot(steps, data['rewards'], 
                color=colors[task_type], linewidth=1.5, 
                alpha=0.7, label=labels[task_type])
    ax2.set_xlabel('步数')
    ax2.set_ylabel('即时奖励')
    ax2.set_title('即时奖励对比')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 累积奖励对比
    ax3 = axes[1, 0]
    for task_type in tasks:
        data = task_data[task_type]
        cumulative = np.cumsum(data['rewards'])
        steps = range(len(cumulative))
        ax3.plot(steps, cumulative, 
                color=colors[task_type], linewidth=2, 
                alpha=0.7, label=labels[task_type])
    ax3.set_xlabel('步数')
    ax3.set_ylabel('累积奖励')
    ax3.set_title('累积奖励对比')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 统计对比
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    comparison_text = "任务性能对比\n" + "="*40 + "\n\n"
    for task_type in tasks:
        data = task_data[task_type]
        comparison_text += f"{labels[task_type]}:\n"
        comparison_text += f"  总步数: {len(data['rewards'])}\n"
        comparison_text += f"  累积奖励: {data['cumulative_reward']:.2f}\n"
        comparison_text += f"  平均奖励: {np.mean(data['rewards']):.4f}\n"
        comparison_text += f"  奖励标准差: {np.std(data['rewards']):.4f}\n\n"
    
    ax4.text(0.1, 0.9, comparison_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
            family='monospace')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('task_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    """主函数"""
    print("="*70)
    print("任务可视化演示")
    print("="*70)
    
    # 1. 能效任务可视化
    print("\n[1] 运行能效任务...")
    visualizer_energy = TaskVisualizer('energy_efficiency', max_steps=500)
    visualizer_energy.run_episode()
    visualizer_energy.visualize()
    
    # 2. 路径跟随任务可视化
    print("\n[2] 运行路径跟随任务...")
    visualizer_path = TaskVisualizer('path_following', max_steps=500)
    visualizer_path.run_episode()
    visualizer_path.visualize()
    
    # 3. 任务对比
    print("\n[3] 比较不同任务...")
    compare_tasks()
    
    print("\n"+"="*70)
    print("✓ 所有可视化完成！")
    print("  - 生成的图片已保存")
    print("  - task_energy_efficiency_visualization.png")
    print("  - task_path_following_visualization.png")
    print("  - task_comparison.png")
    print("="*70)


if __name__ == "__main__":
    main()


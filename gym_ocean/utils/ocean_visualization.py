#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
海洋环境AUV监测可视化模块 (Ocean Environment AUV Monitoring Visualization)

专门为AUV海洋任务设计的可视化系统，提供：
1. 海洋环境3D可视化（深度梯度、海流、温度层）
2. AUV跟踪性能监测（跟踪误差、路径偏差、稳定性）
3. 能量消耗分析（推进器功率、电池状态、效率）
4. 任务执行监控（任务进度、安全状态、性能指标）

使用matplotlib实现，配色和风格贴近真实海洋环境
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Circle, FancyBboxPatch
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import pandas as pd
from typing import List, Dict, Optional, Union, Tuple
import warnings

warnings.filterwarnings('ignore')

# 科学论文风格配色方案
OCEAN_COLORS = {
    'deep_ocean': '#1e3a8a',      # 深海蓝（用于深度表示）
    'mid_ocean': '#3b82f6',       # 中层海蓝
    'shallow_ocean': '#60a5fa',   # 浅海蓝
    'surface': '#93c5fd',         # 海面浅蓝
    'seafloor': '#6b7280',        # 海底灰色
    'auv_track': '#dc2626',       # AUV轨迹红色
    'reference_path': '#16a34a',  # 参考路径绿色
    'obstacle': '#9333ea',        # 障碍物紫色
    'current': '#06b6d4',         # 海流青色
    'energy_high': '#22c55e',     # 高能量绿色
    'energy_mid': '#eab308',      # 中能量黄色
    'energy_low': '#f97316',      # 低能量橙色
    'energy_critical': '#ef4444', # 危险能量红色
    'grid': '#e5e7eb',            # 网格浅灰
    'text': '#111827'             # 文字深灰
}

# 设置matplotlib的科学论文风格
def set_ocean_style():
    """设置科学论文风格的matplotlib配置"""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#333333',
        'axes.labelcolor': OCEAN_COLORS['text'],
        'text.color': OCEAN_COLORS['text'],
        'xtick.color': OCEAN_COLORS['text'],
        'ytick.color': OCEAN_COLORS['text'],
        'grid.color': OCEAN_COLORS['grid'],
        'grid.alpha': 0.5,
        'grid.linestyle': '-',
        'grid.linewidth': 0.5,
        'lines.linewidth': 2,
        'font.size': 10,
        'font.family': 'sans-serif',
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'legend.fontsize': 9,
        'legend.facecolor': 'white',
        'legend.edgecolor': '#333333',
        'legend.framealpha': 0.9,
        'axes.spines.top': False,
        'axes.spines.right': False
    })


class OceanEnvironmentVisualizer:
    """海洋环境3D可视化器"""

    @staticmethod
    def plot_3d_ocean_environment(path, obstacles, current_field=None, depth_range=(0, 100)):
        """
        绘制3D海洋环境，包含深度梯度、海流场和障碍物

        Args:
            path: 参考路径
            obstacles: 障碍物列表
            current_field: 海流场数据
            depth_range: 深度范围（正值表示水下深度，0为海面）
        """
        set_ocean_style()
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 设置深度梯度背景
        OceanEnvironmentVisualizer._add_depth_gradient(ax, depth_range)

        # 绘制海底地形（在底部）
        OceanEnvironmentVisualizer._add_seafloor(ax, depth_range[1])

        # 绘制参考路径（转换深度为正值）
        if path and hasattr(path, 'wps') and path.wps is not None:
            wps = path.wps.copy()
            # 将负的深度值转换为正值（Down坐标转换）
            wps[:, 2] = -wps[:, 2] if wps[:, 2].mean() < 0 else wps[:, 2]

            ax.plot3D(wps[:, 0], wps[:, 1], wps[:, 2],
                     color=OCEAN_COLORS['reference_path'],
                     linewidth=3, alpha=0.8,
                     label='Reference Path',
                     linestyle='--')

            # 添加航点标记
            ax.scatter3D(wps[:, 0], wps[:, 1], wps[:, 2],
                        color=OCEAN_COLORS['reference_path'],
                        s=50, marker='o', alpha=0.9)

        # 绘制障碍物（如礁石、海底山等）
        if obstacles:
            for i, obs in enumerate(obstacles):
                # 转换障碍物深度
                obs_converted = type('obj', (object,), {
                    'N': obs.N,
                    'E': obs.E,
                    'D': -obs.D if obs.D < 0 else obs.D,
                    'r': obs.r
                })()
                OceanEnvironmentVisualizer._add_ocean_obstacle(ax, obs_converted, i)

        # 绘制海流场
        if current_field is not None:
            OceanEnvironmentVisualizer._add_current_field(ax, current_field)

        # 设置轴标签和标题
        ax.set_xlabel('North [m]', fontsize=12)
        ax.set_ylabel('East [m]', fontsize=12)
        ax.set_zlabel('Depth [m] ↓', fontsize=12)  # 箭头表示向下
        ax.set_title('AUV Ocean Environment', fontsize=14, pad=20)

        # 设置3D图背景为白色
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')

        # 设置视角（从上往下看）
        ax.view_init(elev=20, azim=-45)

        # 反转Z轴（深度增加向下）
        ax.invert_zaxis()

        # 添加图例
        ax.legend(loc='upper right', framealpha=0.9)

        # 设置网格
        ax.grid(True, alpha=0.3)

        return ax

    @staticmethod
    def _add_depth_gradient(ax, depth_range):
        """添加深度梯度效果"""
        # 使用渐变的水平面来表示深度
        x = np.linspace(-100, 100, 10)
        y = np.linspace(-100, 100, 10)
        X, Y = np.meshgrid(x, y)

        depths = np.linspace(depth_range[0], depth_range[1], 5)
        for i, depth in enumerate(depths[:-1]):
            Z = np.ones_like(X) * depth
            # 浅层颜色较浅，深层颜色较深
            alpha = 0.05 + 0.1 * (i / len(depths))
            # 从浅到深的蓝色渐变
            color = OCEAN_COLORS['surface'] if i == 0 else (
                    OCEAN_COLORS['shallow_ocean'] if i < 3 else OCEAN_COLORS['mid_ocean']
            )
            ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0, antialiased=True)

    @staticmethod
    def _add_seafloor(ax, depth, terrain=None):
        """
        添加海底地形

        Args:
            ax: 3D轴
            depth: 默认深度
            terrain: SeafloorTerrain对象（可选）
        """
        if terrain is not None:
            # 使用精确地形
            from matplotlib import cm
            surf = ax.plot_surface(terrain.X, terrain.Y, terrain.Z,
                                  cmap='terrain', alpha=0.8,
                                  linewidth=0, antialiased=True,
                                  vmin=terrain.Z.min(), vmax=terrain.Z.max())

            # 添加等深线
            ax.contour(terrain.X, terrain.Y, terrain.Z,
                      levels=10, colors='black', alpha=0.2,
                      linewidths=0.5, offset=terrain.Z.max())
        else:
            # 使用简单地形
            x = np.linspace(-50, 50, 20)
            y = np.linspace(-50, 50, 20)
            X, Y = np.meshgrid(x, y)
            # 海底地形起伏（在底部）
            Z = depth - 5 * np.sin(X/20) * np.cos(Y/20) - np.random.randn(20, 20) * 0.5

            ax.plot_surface(X, Y, Z, color=OCEAN_COLORS['seafloor'],
                           alpha=0.3, linewidth=0, antialiased=True, shade=True)

    @staticmethod
    def _add_ocean_obstacle(ax, obstacle, idx):
        """添加海洋障碍物（礁石、海山等）"""
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 20)
        x = obstacle.r * np.outer(np.cos(u), np.sin(v)) + obstacle.N
        y = obstacle.r * np.outer(np.sin(u), np.sin(v)) + obstacle.E
        z = obstacle.r * np.outer(np.ones(np.size(u)), np.cos(v)) + obstacle.D

        ax.plot_surface(x, y, z, color=OCEAN_COLORS['obstacle'],
                       alpha=0.7, shade=True,
                       label=f'Obstacle {idx+1}' if idx == 0 else '')

    @staticmethod
    def _add_current_field(ax, current_field):
        """添加海流场可视化"""
        # 简化的海流场可视化
        x, y, z = current_field['positions']
        u, v, w = current_field['velocities']

        ax.quiver(x, y, z, u, v, w,
                 color=OCEAN_COLORS['current'],
                 alpha=0.5, arrow_length_ratio=0.3,
                 label='Ocean Current')


class AUVTrackingMonitor:
    """AUV跟踪性能监测器"""

    @staticmethod
    def plot_tracking_performance(sim_df, window_size=100):
        """
        绘制AUV跟踪性能指标

        Args:
            sim_df: 仿真数据DataFrame
            window_size: 移动平均窗口大小
        """
        set_ocean_style()
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        fig.suptitle('AUV Tracking Performance Monitor', fontsize=16)

        # 1. 横向跟踪误差
        ax = axes[0, 0]
        if 'cross_track_error' in sim_df.columns:
            error = sim_df['cross_track_error']
            ax.plot(sim_df['Time'], error, color=OCEAN_COLORS['auv_track'], alpha=0.6, label='Raw')
            # 移动平均
            error_ma = error.rolling(window=window_size, min_periods=1).mean()
            ax.plot(sim_df['Time'], error_ma, color=OCEAN_COLORS['energy_high'], linewidth=2, label='Moving Avg')
            ax.fill_between(sim_df['Time'], 0, error, color=OCEAN_COLORS['auv_track'], alpha=0.3)

        ax.set_ylabel('Cross Track Error [m]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Lateral Tracking Error')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 深度跟踪误差
        ax = axes[0, 1]
        if r'$D$' in sim_df.columns and 'desired_depth' in sim_df.columns:
            depth_error = sim_df[r'$D$'] - sim_df['desired_depth']
            ax.plot(sim_df['Time'], depth_error, color=OCEAN_COLORS['shallow_ocean'], alpha=0.6, label='Raw')
            depth_error_ma = depth_error.rolling(window=window_size, min_periods=1).mean()
            ax.plot(sim_df['Time'], depth_error_ma, color=OCEAN_COLORS['surface'], linewidth=2, label='Moving Avg')

            # 添加安全区域
            ax.axhspan(-2, 2, alpha=0.2, color=OCEAN_COLORS['energy_high'], label='Safe Zone')

        ax.set_ylabel('Depth Error [m]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Depth Control Performance')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. 航向角跟踪
        ax = axes[1, 0]
        if r'$\psi$' in sim_df.columns and 'desired_heading' in sim_df.columns:
            heading = np.rad2deg(sim_df[r'$\psi$'])
            desired = np.rad2deg(sim_df['desired_heading'])
            ax.plot(sim_df['Time'], heading, color=OCEAN_COLORS['auv_track'], label='Actual')
            ax.plot(sim_df['Time'], desired, color=OCEAN_COLORS['reference_path'],
                   linestyle='--', label='Desired')

        ax.set_ylabel('Heading [deg]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Heading Angle Tracking')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. 速度跟踪
        ax = axes[1, 1]
        if 'u' in sim_df.columns:
            speed = sim_df['u']
            ax.plot(sim_df['Time'], speed, color=OCEAN_COLORS['current'], label='Surge Speed')

            if 'v' in sim_df.columns:
                ax.plot(sim_df['Time'], sim_df['v'], color=OCEAN_COLORS['shallow_ocean'],
                       alpha=0.7, label='Sway Speed')
            if 'w' in sim_df.columns:
                ax.plot(sim_df['Time'], sim_df['w'], color=OCEAN_COLORS['mid_ocean'],
                       alpha=0.7, label='Heave Speed')

        ax.set_ylabel('Velocity [m/s]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Velocity Components')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. 路径完成度
        ax = axes[2, 0]
        if 'path_progress' in sim_df.columns:
            progress = sim_df['path_progress'] * 100
            ax.fill_between(sim_df['Time'], 0, progress,
                           color=OCEAN_COLORS['energy_high'], alpha=0.5)
            ax.plot(sim_df['Time'], progress, color=OCEAN_COLORS['energy_high'], linewidth=2)

            # 添加里程碑标记
            milestones = [25, 50, 75, 100]
            for milestone in milestones:
                ax.axhline(y=milestone, color=OCEAN_COLORS['grid'],
                          linestyle=':', alpha=0.5)

        ax.set_ylabel('Path Progress [%]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Mission Progress')
        ax.set_ylim([0, 105])
        ax.grid(True, alpha=0.3)

        # 6. 稳定性指标
        ax = axes[2, 1]
        AUVTrackingMonitor._plot_stability_metrics(ax, sim_df)

        plt.tight_layout()
        return fig

    @staticmethod
    def _plot_stability_metrics(ax, sim_df):
        """绘制稳定性指标"""
        metrics = []
        labels = []

        # 计算各种稳定性指标
        if r'$\psi$' in sim_df.columns:
            heading_stability = 1.0 / (1.0 + np.diff(sim_df[r'$\psi$']).std())
            metrics.append(heading_stability)
            labels.append('Heading')

        if 'u' in sim_df.columns:
            speed_stability = 1.0 / (1.0 + np.diff(sim_df['u']).std())
            metrics.append(speed_stability)
            labels.append('Speed')

        if r'$D$' in sim_df.columns:
            depth_stability = 1.0 / (1.0 + np.diff(sim_df[r'$D$']).std())
            metrics.append(depth_stability)
            labels.append('Depth')

        if 'cross_track_error' in sim_df.columns:
            tracking_stability = 1.0 / (1.0 + sim_df['cross_track_error'].std())
            metrics.append(tracking_stability)
            labels.append('Tracking')

        # 创建雷达图
        if metrics:
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
            metrics = np.array(metrics)

            # 闭合图形
            angles = np.concatenate((angles, [angles[0]]))
            metrics = np.concatenate((metrics, [metrics[0]]))

            ax = plt.subplot(3, 2, 6, projection='polar')
            ax.plot(angles, metrics, color=OCEAN_COLORS['energy_high'], linewidth=2)
            ax.fill(angles, metrics, color=OCEAN_COLORS['energy_high'], alpha=0.25)

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels)
            ax.set_ylim(0, 1)
            ax.set_title('Stability Metrics', y=1.08)
            ax.grid(True, alpha=0.3)


class EnergyConsumptionAnalyzer:
    """能量消耗分析器"""

    @staticmethod
    def plot_energy_analysis(sim_df):
        """
        绘制能量消耗分析图表

        Args:
            sim_df: 仿真数据DataFrame
        """
        set_ocean_style()
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle('AUV Energy Consumption Analysis', fontsize=16)

        # 1. 推进器功率消耗
        ax = axes[0, 0]
        if 'n' in sim_df.columns:  # 推进器转速
            # 功率 ∝ n³
            power = np.abs(sim_df['n'] ** 3) / 1e9  # 归一化
            ax.plot(sim_df['Time'], power, color=OCEAN_COLORS['energy_mid'], linewidth=2)
            ax.fill_between(sim_df['Time'], 0, power, color=OCEAN_COLORS['energy_mid'], alpha=0.3)

            # 添加功率等级
            ax.axhline(y=0.5, color=OCEAN_COLORS['energy_high'],
                      linestyle='--', alpha=0.5, label='Efficient')
            ax.axhline(y=1.0, color=OCEAN_COLORS['energy_low'],
                      linestyle='--', alpha=0.5, label='Warning')
            ax.axhline(y=1.5, color=OCEAN_COLORS['energy_critical'],
                      linestyle='--', alpha=0.5, label='Critical')

        ax.set_ylabel('Propeller Power [normalized]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Thruster Power Consumption')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 控制面功率消耗
        ax = axes[0, 1]
        control_power = 0
        if 'delta_r' in sim_df.columns and 'delta_s' in sim_df.columns:
            # 舵面偏转功率
            rudder_power = np.abs(sim_df['delta_r']) * 100
            stern_power = np.abs(sim_df['delta_s']) * 100
            control_power = rudder_power + stern_power

            ax.plot(sim_df['Time'], rudder_power, color=OCEAN_COLORS['current'],
                   label='Rudder', alpha=0.8)
            ax.plot(sim_df['Time'], stern_power, color=OCEAN_COLORS['shallow_ocean'],
                   label='Stern Plane', alpha=0.8)
            ax.plot(sim_df['Time'], control_power, color=OCEAN_COLORS['energy_mid'],
                   label='Total', linewidth=2)

        ax.set_ylabel('Control Surface Power [W]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Control Actuator Power')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. 累积能量消耗
        ax = axes[0, 2]
        if 'n' in sim_df.columns:
            power = np.abs(sim_df['n'] ** 3) / 1e9
            cumulative_energy = np.cumsum(power * 0.1)  # 假设时间步长0.1s

            ax.plot(sim_df['Time'], cumulative_energy, color=OCEAN_COLORS['energy_mid'], linewidth=2)
            ax.fill_between(sim_df['Time'], 0, cumulative_energy,
                           color=OCEAN_COLORS['energy_mid'], alpha=0.3)

            # 添加电池容量线
            battery_capacity = cumulative_energy.max() * 1.2
            ax.axhline(y=battery_capacity, color=OCEAN_COLORS['energy_critical'],
                      linestyle='--', linewidth=2, label='Battery Limit')

        ax.set_ylabel('Cumulative Energy [kWh]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Total Energy Consumption')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. 能效比（距离/能量）
        ax = axes[1, 0]
        if r'$N$' in sim_df.columns and r'$E$' in sim_df.columns:
            # 计算行驶距离
            positions = sim_df[[r'$N$', r'$E$']].values
            distances = np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1))
            cumulative_distance = np.concatenate(([0], np.cumsum(distances)))

            if len(cumulative_energy) > 0:
                efficiency = cumulative_distance / (cumulative_energy + 1e-6)
                ax.plot(sim_df['Time'], efficiency, color=OCEAN_COLORS['energy_high'], linewidth=2)

                # 颜色编码效率等级
                high_eff = efficiency > np.percentile(efficiency, 75)
                mid_eff = (efficiency > np.percentile(efficiency, 25)) & (~high_eff)
                low_eff = efficiency <= np.percentile(efficiency, 25)

                ax.scatter(sim_df['Time'][high_eff], efficiency[high_eff],
                          color=OCEAN_COLORS['energy_high'], s=5, alpha=0.5)
                ax.scatter(sim_df['Time'][mid_eff], efficiency[mid_eff],
                          color=OCEAN_COLORS['energy_mid'], s=5, alpha=0.5)
                ax.scatter(sim_df['Time'][low_eff], efficiency[low_eff],
                          color=OCEAN_COLORS['energy_critical'], s=5, alpha=0.5)

        ax.set_ylabel('Efficiency [m/kWh]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Energy Efficiency')
        ax.grid(True, alpha=0.3)

        # 5. 瞬时功率分布
        ax = axes[1, 1]
        if 'n' in sim_df.columns:
            power = np.abs(sim_df['n'] ** 3) / 1e9
            ax.hist(power, bins=50, color=OCEAN_COLORS['energy_mid'],
                   alpha=0.7, edgecolor=OCEAN_COLORS['grid'])

            # 添加统计信息
            mean_power = power.mean()
            ax.axvline(x=mean_power, color=OCEAN_COLORS['energy_high'],
                      linestyle='--', linewidth=2, label=f'Mean: {mean_power:.2f}')

        ax.set_xlabel('Power [normalized]')
        ax.set_ylabel('Frequency')
        ax.set_title('Power Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. 电池状态模拟
        ax = axes[1, 2]
        EnergyConsumptionAnalyzer._plot_battery_status(ax, sim_df)

        plt.tight_layout()
        return fig

    @staticmethod
    def _plot_battery_status(ax, sim_df):
        """绘制电池状态"""
        if 'n' in sim_df.columns:
            power = np.abs(sim_df['n'] ** 3) / 1e9
            cumulative_energy = np.cumsum(power * 0.1)

            # 模拟电池容量
            battery_capacity = cumulative_energy.max() * 1.2
            battery_remaining = battery_capacity - cumulative_energy
            battery_percentage = (battery_remaining / battery_capacity) * 100

            # 根据电池电量设置颜色
            colors = []
            for pct in battery_percentage:
                if pct > 50:
                    colors.append(OCEAN_COLORS['energy_high'])
                elif pct > 25:
                    colors.append(OCEAN_COLORS['energy_mid'])
                elif pct > 10:
                    colors.append(OCEAN_COLORS['energy_low'])
                else:
                    colors.append(OCEAN_COLORS['energy_critical'])

            # 绘制电池电量
            for i in range(len(sim_df['Time']) - 1):
                ax.fill_between(sim_df['Time'].iloc[i:i+2],
                               0, battery_percentage[i:i+2],
                               color=colors[i], alpha=0.8)

            ax.plot(sim_df['Time'], battery_percentage,
                   color=OCEAN_COLORS['text'], linewidth=2)

            # 添加警告线
            ax.axhline(y=50, color=OCEAN_COLORS['energy_mid'],
                      linestyle=':', alpha=0.5, label='50% Warning')
            ax.axhline(y=25, color=OCEAN_COLORS['energy_low'],
                      linestyle=':', alpha=0.5, label='25% Low')
            ax.axhline(y=10, color=OCEAN_COLORS['energy_critical'],
                      linestyle=':', alpha=0.5, label='10% Critical')

        ax.set_ylabel('Battery Level [%]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Battery Status')
        ax.set_ylim([0, 105])
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)


class MissionSummaryVisualizer:
    """任务总结可视化器"""

    @staticmethod
    def plot_mission_summary(sim_dfs, labels=None):
        """
        绘制多个任务的对比总结

        Args:
            sim_dfs: 仿真数据DataFrame列表
            labels: 任务/算法标签
        """
        set_ocean_style()

        if labels is None:
            labels = [f'Mission {i+1}' for i in range(len(sim_dfs))]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('AUV Mission Performance Summary', fontsize=16)

        # 1. 跟踪误差对比
        ax = axes[0, 0]
        for sim_df, label in zip(sim_dfs, labels):
            if 'cross_track_error' in sim_df.columns:
                ax.plot(sim_df['Time'], sim_df['cross_track_error'],
                       linewidth=2, alpha=0.8, label=label)

        ax.set_ylabel('Cross Track Error [m]')
        ax.set_xlabel('Time [s]')
        ax.set_title('Tracking Error Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 能量消耗对比
        ax = axes[0, 1]
        energy_data = []
        for sim_df, label in zip(sim_dfs, labels):
            if 'n' in sim_df.columns:
                power = np.abs(sim_df['n'] ** 3) / 1e9
                total_energy = np.sum(power * 0.1)
                energy_data.append(total_energy)

        if energy_data:
            bars = ax.bar(labels, energy_data, color=OCEAN_COLORS['energy_mid'],
                         edgecolor=OCEAN_COLORS['grid'], linewidth=2)

            # 根据能量消耗设置颜色
            for bar, energy in zip(bars, energy_data):
                if energy < np.mean(energy_data):
                    bar.set_color(OCEAN_COLORS['energy_high'])
                elif energy > np.mean(energy_data) * 1.2:
                    bar.set_color(OCEAN_COLORS['energy_critical'])

        ax.set_ylabel('Total Energy [kWh]')
        ax.set_title('Energy Consumption Comparison')
        ax.grid(True, alpha=0.3, axis='y')

        # 3. 任务完成时间
        ax = axes[1, 0]
        completion_times = [sim_df['Time'].iloc[-1] for sim_df in sim_dfs]
        bars = ax.bar(labels, completion_times, color=OCEAN_COLORS['current'],
                     edgecolor=OCEAN_COLORS['grid'], linewidth=2)

        ax.set_ylabel('Mission Duration [s]')
        ax.set_title('Mission Completion Time')
        ax.grid(True, alpha=0.3, axis='y')

        # 4. 综合性能雷达图
        ax = plt.subplot(2, 2, 4, projection='polar')
        MissionSummaryVisualizer._plot_performance_radar(ax, sim_dfs, labels)

        plt.tight_layout()
        return fig

    @staticmethod
    def _plot_performance_radar(ax, sim_dfs, labels):
        """绘制性能雷达图"""
        metrics = ['Tracking\nAccuracy', 'Energy\nEfficiency', 'Speed\nStability',
                  'Path\nSmoothness', 'Mission\nTime']
        num_metrics = len(metrics)

        angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形

        for sim_df, label in zip(sim_dfs, labels):
            values = []

            # 计算各项指标（归一化到0-1）
            # 跟踪精度
            if 'cross_track_error' in sim_df.columns:
                accuracy = 1.0 / (1.0 + sim_df['cross_track_error'].mean())
            else:
                accuracy = 0.5
            values.append(accuracy)

            # 能效
            if 'n' in sim_df.columns:
                power = np.abs(sim_df['n'] ** 3) / 1e9
                efficiency = 1.0 / (1.0 + power.mean())
            else:
                efficiency = 0.5
            values.append(efficiency)

            # 速度稳定性
            if 'u' in sim_df.columns:
                stability = 1.0 / (1.0 + sim_df['u'].std())
            else:
                stability = 0.5
            values.append(stability)

            # 路径平滑度
            if r'$\psi$' in sim_df.columns:
                smoothness = 1.0 / (1.0 + np.diff(sim_df[r'$\psi$']).std())
            else:
                smoothness = 0.5
            values.append(smoothness)

            # 任务时间（反向）
            time_score = 1.0 / (1.0 + sim_df['Time'].iloc[-1] / 1000)
            values.append(time_score)

            values += values[:1]  # 闭合

            ax.plot(angles, values, linewidth=2, label=label)
            ax.fill(angles, values, alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Metrics', y=1.08)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True, alpha=0.3)


# 统一接口类
class OceanAUVVisualizer:
    """海洋AUV可视化统一接口"""

    def __init__(self):
        self.env_viz = OceanEnvironmentVisualizer()
        self.tracking_viz = AUVTrackingMonitor()
        self.energy_viz = EnergyConsumptionAnalyzer()
        self.summary_viz = MissionSummaryVisualizer()

    def create_mission_dashboard(self, env, sim_df):
        """
        创建完整的任务监控仪表板

        Args:
            env: 环境对象
            sim_df: 仿真数据

        Returns:
            dict: 包含所有图形的字典
        """
        set_ocean_style()
        dashboard = {}

        # 3D海洋环境
        dashboard['ocean_environment'] = self.env_viz.plot_3d_ocean_environment(
            env.path, env.obstacles
        )

        # 跟踪性能监测
        dashboard['tracking_performance'] = self.tracking_viz.plot_tracking_performance(sim_df)

        # 能量消耗分析
        dashboard['energy_analysis'] = self.energy_viz.plot_energy_analysis(sim_df)

        return dashboard

    def create_comparison_dashboard(self, env, sim_dfs, labels=None):
        """
        创建多任务对比仪表板

        Args:
            env: 环境对象
            sim_dfs: 仿真数据列表
            labels: 标签列表

        Returns:
            dict: 包含对比图形的字典
        """
        dashboard = {}

        # 任务总结对比
        dashboard['mission_summary'] = self.summary_viz.plot_mission_summary(sim_dfs, labels)

        return dashboard
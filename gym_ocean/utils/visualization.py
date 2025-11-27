#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化工具模块 (Visualization Utilities Module)

该模块提供了AUV（自主水下航行器）系统的综合可视化功能，包括3D环境渲染、
仿真数据可视化和性能分析图表。模块采用面向对象设计，分为三个主要类别：
环境可视化、仿真可视化和分析可视化。

主要功能模块:
    - EnvironmentVisualizer: 3D环境和场景可视化
        * 路径和障碍物渲染
        * 传感器数据调试可视化
        * AUV轨迹显示
        * 多轨迹对比
    
    - SimulationVisualizer: 仿真时间序列数据可视化
        * 状态轨迹绘制（位置、姿态、速度）
        * 控制输入显示
        * 误差分析图表
        * 海流数据可视化
    
    - AnalysisVisualizer: 性能分析和统计图表
        * 奖励函数可视化
        * 积分绝对误差(IAE)计算
        * 性能指标对比
    
    - UnifiedVisualizer: 统一可视化接口
        * 完整仿真分析
        * 多仿真对比
        * 一站式可视化服务

设计特点:
    - 模块化设计，功能分离
    - 一致的绘图样式和配色方案
    - 支持批量数据处理和对比
    - 兼容matplotlib和pandas绘图接口
    - 提供便捷函数保持向后兼容性

使用示例:
    # 基本3D环境可视化
    ax = EnvironmentVisualizer.plot_3d_environment(path, obstacles)
    
    # 完整仿真分析
    viz = UnifiedVisualizer()
    axes = viz.plot_complete_simulation_analysis(env, sim_df)

依赖库:
    - matplotlib: 主要绘图库
    - numpy: 数值计算
    - pandas: 数据处理
    - skimage: 图像处理
    - cycler: 颜色和样式循环

作者: AUV项目组
创建时间: 2023
最后修改: 2024
版本: 2.0
"""

import numpy as np
import matplotlib.pyplot as plt
import skimage.measure
from pandas import DataFrame
from cycler import cycler

# 尝试导入交互式可视化功能
try:
    from .interactive_visualization import (
        InteractiveUnifiedVisualizer,
        plot_interactive_3d,
        plot_interactive_multiple_3d,
        plot_performance_analysis,
        create_full_analysis_dashboard
    )
    INTERACTIVE_AVAILABLE = True
except ImportError:
    INTERACTIVE_AVAILABLE = False
    print("交互式可视化功能不可用。请安装plotly: pip install plotly")


class EnvironmentVisualizer:
    """
    环境可视化工具类

    负责绘制AUV 3D环境场景，包括：
    - 路径和障碍物
    - 海底地形
    - 传感器数据调试
    - 场景图绘制
    """

    @staticmethod
    def plot_3d_environment(path, obstacles, wps_on=True, terrain=None):
        """
        绘制3D环境，包括路径、障碍物和海底地形

        Args:
            path: 路径对象
            obstacles: 障碍物列表
            wps_on: 是否显示航点
            terrain: 海底地形对象（可选）

        Returns:
            ax: matplotlib 3D轴对象
        """
        ax = path.plot_path(wps_on)

        # 绘制海底地形
        if terrain is not None:
            EnvironmentVisualizer._plot_terrain(ax, terrain)

        # 绘制障碍物
        for obstacle in obstacles:
            ax.plot_surface(*obstacle.return_plot_variables(), color='r')
        return EnvironmentVisualizer.axis_equal_3d(ax)

    @staticmethod
    def _plot_terrain(ax, terrain, alpha=0.6, cmap='terrain'):
        """
        在3D图中绘制海底地形

        Args:
            ax: matplotlib 3D轴对象
            terrain: Terrain对象
            alpha: 透明度
            cmap: 颜色映射
        """
        # 获取地形数据
        terrain_data = terrain.terrain_data
        x_grid, y_grid = terrain_data.shape

        # 创建网格坐标
        x = np.linspace(terrain.x_min, terrain.x_max, x_grid)
        y = np.linspace(terrain.y_min, terrain.y_max, y_grid)
        X, Y = np.meshgrid(x, y)

        # Z值为负深度（NED坐标系中D为正向下）
        Z = -terrain_data.T  # 转置以匹配meshgrid

        # 绘制地形表面
        surf = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=alpha,
                              linewidth=0, antialiased=True)

        # 添加等深线投影到底部
        z_min = Z.min()
        ax.contour(X, Y, Z, zdir='z', offset=z_min - 5,
                  levels=10, cmap='Blues', alpha=0.5)

        return surf

    @staticmethod
    def plot_terrain_2d(terrain, ax=None, show_colorbar=True):
        """
        绘制2D等深线图

        Args:
            terrain: Terrain对象
            ax: matplotlib轴对象（可选）
            show_colorbar: 是否显示颜色条

        Returns:
            ax: matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))

        terrain_data = terrain.terrain_data
        x_grid, y_grid = terrain_data.shape

        x = np.linspace(terrain.x_min, terrain.x_max, x_grid)
        y = np.linspace(terrain.y_min, terrain.y_max, y_grid)
        X, Y = np.meshgrid(x, y)
        Z = terrain_data.T

        # 绘制填充等深线
        cs = ax.contourf(X, Y, Z, levels=20, cmap='ocean', extend='both')

        # 绘制等深线
        contours = ax.contour(X, Y, Z, levels=10, colors='black',
                             alpha=0.5, linewidths=0.5)
        ax.clabel(contours, inline=True, fontsize=8, fmt='%.0fm')

        if show_colorbar:
            plt.colorbar(cs, ax=ax, label='Depth [m]')

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_title('Seafloor Bathymetry')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        return ax
    
    @staticmethod
    def plot_section3_scene(path, obstacles, vessel_position):
        """
        绘制3D场景图，用于论文第三章
        
        Args:
            path: 路径对象
            obstacles: 障碍物列表  
            vessel_position: AUV位置
            
        Returns:
            ax: 配置好的matplotlib 3D轴对象
        """
        plt.rc('lines', linewidth=1.5)
        ax = EnvironmentVisualizer.plot_3d_environment(path, obstacles, wps_on=False)
        ax.set_xlabel(xlabel="North [m]", fontsize=14)
        ax.set_ylabel(ylabel="East [m]", fontsize=14)
        ax.set_zlabel(zlabel="Down [m]", fontsize=14)
        ax.xaxis.set_tick_params(labelsize=12)
        ax.yaxis.set_tick_params(labelsize=12)
        ax.zaxis.set_tick_params(labelsize=12)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([-50, 0, 50])
        ax.set_zticks([-50, 0, 50])
        ax.view_init(elev=-165, azim=-35)
        ax.scatter3D(*vessel_position, label="Initial Position", color="y")

        EnvironmentVisualizer.axis_equal_3d(ax)
        ax.legend(fontsize=14)
        return ax
    
    @staticmethod
    def plot_3d_trajectory(path, obstacles, sim_df, wps_on=False, terrain=None):
        """
        绘制AUV在3D环境中的轨迹

        Args:
            path: 路径对象
            obstacles: 障碍物列表
            sim_df: 仿真数据DataFrame
            wps_on: 是否显示航点
            terrain: 海底地形对象（可选）

        Returns:
            ax: matplotlib 3D轴对象
        """
        plt.rcdefaults()
        plt.rc('lines', linewidth=1.5)
        ax = EnvironmentVisualizer.plot_3d_environment(path, obstacles, wps_on, terrain)
        ax.plot3D(sim_df[r"$N$"], sim_df[r"$E$"], sim_df[r"$D$"],
                  color="#EECC55", label="AUV Path")
        ax.set_xlabel(xlabel="North [m]", fontsize=14)
        ax.set_ylabel(ylabel="East [m]", fontsize=14)
        ax.set_zlabel(zlabel="Down [m]", fontsize=14)
        ax.legend(loc="upper right", fontsize=14)
        return ax
    
    @staticmethod
    def plot_multiple_3d_trajectories(path, obstacles, sim_dfs, labels=None):
        """
        绘制多条AUV轨迹在3D环境中
        
        Args:
            path: 路径对象
            obstacles: 障碍物列表
            sim_dfs: 仿真数据DataFrame列表
            labels: 轨迹标签列表
            
        Returns:
            ax: matplotlib 3D轴对象
        """
        plt.rcdefaults()
        colors = ['#EE6666', '#88BB44', '#EECC55']
        styles = ["dashed", "dashed", "dashed"]
        
        plt.rc('lines', linewidth=1.5)
        ax = EnvironmentVisualizer.plot_3d_environment(path, obstacles)
        
        for i, sim_df in enumerate(sim_dfs):
            color = colors[i % len(colors)]
            style = styles[i % len(styles)]
            ax.plot3D(sim_df[r"$N$"], sim_df[r"$E$"], sim_df[r"$D$"], 
                      color=color, linestyle=style)
        
        ax.set_xlabel(xlabel="North [m]", fontsize=14)
        ax.set_ylabel(ylabel="East [m]", fontsize=14)
        ax.set_zlabel(zlabel="Down [m]", fontsize=14)
        
        if labels is None:
            labels = ["Path"] + [f"Trajectory {i+1}" for i in range(len(sim_dfs))]
        ax.legend(labels, loc="upper right", fontsize=14)
        return ax
    
    @staticmethod
    def axis_equal_3d(ax):
        """
        调整3D图形的轴比例使其相等
        
        Args:
            ax: matplotlib轴对象
            
        Returns:
            ax: 调整后的轴对象
        """
        extents = np.array([getattr(ax, 'get_{}lim'.format(dim))() for dim in 'xyz'])
        sz = extents[:,1] - extents[:,0]
        centers = np.mean(extents, axis=1)
        maxsize = max(abs(sz))
        r = maxsize/2
        for ctr, dim in zip(centers, 'xyz'):
            getattr(ax, 'set_{}lim'.format(dim))(ctr - r, ctr + r)
        return ax
    
    @staticmethod
    def update_sensor_readings_with_plots(env):
        """
        更新声纳数据并渲染3D图形（用于调试）
        
        Args:
            env: PathColav3d环境对象
            
        Returns:
            tuple: (ax, ax2) 两个matplotlib 3D轴对象
        """
        print("Time: {}, Nearby Obstacles: {}".format(env.total_t_steps, len(env.nearby_obstacles)))
        env.sensor_readings = np.zeros(shape=env.sensor_suite, dtype=float)
        
        ax = EnvironmentVisualizer.plot_3d_environment(env.path, env.obstacles)
        ax2 = EnvironmentVisualizer.plot_3d_environment(env.path, env.obstacles)
        
        for obstacle in env.nearby_obstacles:
            for i in range(env.sensor_suite[0]):
                alpha = env.vessel.heading + env.sectors_horizontal[i]
                for j in range(env.sensor_suite[1]):
                    beta = env.vessel.pitch + env.sectors_vertical[j]
                    s, closeness = env.calculate_object_distance(alpha, beta, obstacle)
                    env.sensor_readings[j,i] = max(closeness, env.sensor_readings[j,i])              
                    color = "#05f07a" if s >= env.sonar_range else "#a61717"
                    s_line = np.linspace(0, s, 100)
                    x = env.vessel.position[0] + s_line*np.cos(alpha)*np.cos(beta)
                    y = env.vessel.position[1] + s_line*np.sin(alpha)*np.cos(beta)
                    z = env.vessel.position[2] - s_line*np.sin(beta)
                    ax.plot3D(x, y, z, color=color)
                    if color == "#a61717": 
                        ax2.plot3D(x, y, z, color=color)
                plt.rc('lines', linewidth=1.5)
        
        # 配置第一个图形
        ax.set_xlabel(xlabel="North [m]", fontsize=14)
        ax.set_ylabel(ylabel="East [m]", fontsize=14)
        ax.set_zlabel(zlabel="Down [m]", fontsize=14)
        ax.xaxis.set_tick_params(labelsize=12)
        ax.yaxis.set_tick_params(labelsize=12)
        ax.zaxis.set_tick_params(labelsize=12)
        ax.scatter3D(*env.vessel.position, color="y", s=40, label="AUV")
        print(np.round(env.sensor_readings,3))
        EnvironmentVisualizer.axis_equal_3d(ax)
        ax.legend(fontsize=14)
        
        # 配置第二个图形
        ax2.set_xlabel(xlabel="North [m]", fontsize=14)
        ax2.set_ylabel(ylabel="East [m]", fontsize=14)
        ax2.set_zlabel(zlabel="Down [m]", fontsize=14)
        ax2.xaxis.set_tick_params(labelsize=12)
        ax2.yaxis.set_tick_params(labelsize=12)
        ax2.zaxis.set_tick_params(labelsize=12)
        ax2.scatter3D(*env.vessel.position, color="y", s=40, label="AUV")
        EnvironmentVisualizer.axis_equal_3d(ax2)
        ax2.legend(fontsize=14)
        
        return ax, ax2


class SimulationVisualizer:
    """
    仿真数据可视化工具类
    
    负责绘制仿真过程中的时间序列数据，包括：
    - 状态轨迹
    - 控制输入
    - 误差分析
    """
    
    @staticmethod
    def set_default_plot_style():
        """设置默认绘图样式"""
        colors = (cycler(color=['#EE6666', '#3388BB', '#88DD89', '#EECC55', '#88BB44', '#FFBBBB']) +
                  cycler(linestyle=['-', '-', '-', '--', ':', '-.']))
        plt.rc('axes', facecolor='#ffffff', edgecolor='black',
               axisbelow=True, grid=True, prop_cycle=colors)
        plt.rc('grid', color='gray', linestyle='--')
        plt.rc('xtick', direction='out', color='black', labelsize=14)
        plt.rc('ytick', direction='out', color='black', labelsize=14)
        plt.rc('patch', edgecolor='#ffffff')
        plt.rc('lines', linewidth=2)
    
    @staticmethod
    def plot_attitude(sim_df):
        """绘制姿态轨迹"""
        SimulationVisualizer.set_default_plot_style()
        ax = sim_df.plot(x="Time", y=[r"$\phi$", r"$\theta$", r"$\psi$"], kind="line")
        ax.set_xlabel(xlabel="Time [s]", fontsize=14)
        ax.set_ylabel(ylabel="Angular position [rad]", fontsize=14)
        ax.legend(loc="lower right", fontsize=14)
        ax.set_ylim([-np.pi, np.pi])
        return ax
    
    @staticmethod
    def plot_velocity(sim_df):
        """绘制速度轨迹"""
        SimulationVisualizer.set_default_plot_style()
        ax = sim_df.plot(x="Time", y=[r"$u$", r"$v$"], kind="line")
        ax.plot(sim_df["Time"], sim_df[r"$w$"], dashes=[3,3], color="#88DD89", label=r"$w$")
        ax.plot([0, sim_df["Time"].iloc[-1]], [1.5, 1.5], label=r"$u_d$")
        ax.set_xlabel(xlabel="Time [s]", fontsize=14)
        ax.set_ylabel(ylabel="Velocity [m/s]", fontsize=14)
        ax.legend(loc="lower right", fontsize=14)
        ax.set_ylim([-0.25, 2.25])
        return ax
    
    @staticmethod
    def plot_angular_velocity(sim_df):
        """绘制角速度轨迹"""
        SimulationVisualizer.set_default_plot_style()
        ax = sim_df.plot(x="Time", y=[r"$p$", r"$q$", r"$r$"], kind="line")
        ax.set_xlabel(xlabel="Time [s]", fontsize=14)
        ax.set_ylabel(ylabel="Angular Velocity [rad/s]", fontsize=14)
        ax.legend(loc="lower right", fontsize=14)
        ax.set_ylim([-1, 1])
        return ax
    
    @staticmethod
    def plot_control_inputs(sim_dfs, labels=None):
        """绘制控制输入"""
        SimulationVisualizer.set_default_plot_style()
        colors = ['#EE6666', '#88BB44', '#EECC55']
        
        for i, sim_df in enumerate(sim_dfs):
            color = colors[i % len(colors)]
            plt.plot(sim_df["Time"], sim_df[r"$\delta_s$"], linewidth=2, color=color)
        
        plt.xlabel(xlabel="Time [s]", fontsize=14)
        plt.ylabel(ylabel="Normalized Input", fontsize=14)
        
        if labels:
            plt.legend(labels, loc="lower right", fontsize=14)
        plt.ylim([-1.25, 1.25])
        return plt.gca()
    
    @staticmethod
    def plot_control_errors(sim_dfs, labels=None):
        """绘制控制误差"""
        SimulationVisualizer.set_default_plot_style()
        colors = ['#EE6666', '#88BB44', '#EECC55']
        
        for i, sim_df in enumerate(sim_dfs):
            color = colors[i % len(colors)]
            error = np.sqrt(sim_df[r"e"]**2 + sim_df[r"h"]**2)
            plt.plot(sim_df["Time"], error, linewidth=2, color=color)
        
        plt.xlabel(xlabel="Time [s]", fontsize=14)
        plt.ylabel(ylabel="Tracking Error [m]", fontsize=14)
        
        if labels:
            plt.legend(labels, loc="upper right", fontsize=14)
        return plt.gca()
    
    @staticmethod
    def plot_current_data(sim_df):
        """绘制海流数据"""
        SimulationVisualizer.set_default_plot_style()
        current_labels = [r"$u_c$", r"$v_c$", r"$w_c$"]
        ax = sim_df.plot(x="Time", y=current_labels, linewidth=2, style=["-", "-", "-"])
        ax.set_title("Current", fontsize=18)
        ax.set_xlabel(xlabel="Time [s]", fontsize=14)
        ax.set_ylabel(ylabel="Velocity [m/s]", fontsize=14)
        ax.set_ylim([-1.25, 1.25])
        ax.legend(loc="right", fontsize=14)
        return ax


class AnalysisVisualizer:
    """
    分析可视化工具类
    
    负责绘制分析图表，包括：
    - 奖励函数可视化
    - 性能指标对比
    - 统计分析图表
    """
    
    @staticmethod
    def plot_collision_reward_function():
        """绘制碰撞奖励函数"""
        horizontal_angles = np.linspace(-70, 70, 300)
        vertical_angles = np.linspace(-70, 70, 300)
        gamma_x = 25
        epsilon = 0.05
        sensor_readings = 0.4*np.ones((300, 300))
        image = np.zeros((len(vertical_angles), len(horizontal_angles)))
        
        for i, horizontal_angle in enumerate(horizontal_angles):
            horizontal_factor = (1-(abs(horizontal_angle)/horizontal_angles[-1]))
            for j, vertical_angle in enumerate(vertical_angles):
                vertical_factor = (1-(abs(vertical_angle)/vertical_angles[-1]))
                beta = horizontal_factor*vertical_factor + epsilon
                image[j, i] = beta*(1/(gamma_x*(sensor_readings[j, i])**4))
        
        ax = plt.axes()
        plt.colorbar(plt.imshow(image), ax=ax)
        ax.imshow(image, extent=[-70, 70, -70, 70])
        ax.set_ylabel("Vertical vessel-relative sensor angle [deg]", fontsize=14)
        ax.set_xlabel("Horizontal vessel-relative sensor angle [deg]", fontsize=14)
        ax.xaxis.set_tick_params(labelsize=14)
        ax.yaxis.set_tick_params(labelsize=14)
        return ax
    
    @staticmethod
    def calculate_and_plot_IAE(sim_dfs, labels=None):
        """
        计算并绘制积分绝对误差(IAE)
        
        Args:
            sim_dfs: 仿真数据DataFrame列表
            labels: 数据标签列表
            
        Returns:
            tuple: (cross_track_IAE_list, vertical_track_IAE_list)
        """
        cross_track_IAE = []
        vertical_track_IAE = []
        
        for i, sim_df in enumerate(sim_dfs):
            iae_cross = sim_df[r"e"].abs().sum()
            iae_vertical = sim_df[r"h"].abs().sum()
            cross_track_IAE.append(iae_cross)
            vertical_track_IAE.append(iae_vertical)
            
            label = labels[i] if labels else f"Simulation {i+1}"
            print(f"{label} - IAE Cross track: {iae_cross:.2f}, IAE Vertical track: {iae_vertical:.2f}")
        
        return cross_track_IAE, vertical_track_IAE


class UnifiedVisualizer:
    """
    统一可视化接口
    
    提供一个统一的接口来访问所有可视化功能
    """
    
    def __init__(self):
        self.env_viz = EnvironmentVisualizer()
        self.sim_viz = SimulationVisualizer()
        self.analysis_viz = AnalysisVisualizer()

        # 初始化交互式可视化器（如果可用）
        if INTERACTIVE_AVAILABLE:
            self.interactive_viz = InteractiveUnifiedVisualizer()
    
    def plot_complete_simulation_analysis(self, env, sim_df, show_plots=True):
        """
        绘制完整的仿真分析图表
        
        Args:
            env: 环境对象
            sim_df: 仿真数据DataFrame
            show_plots: 是否显示图表
            
        Returns:
            dict: 包含所有图表轴对象的字典
        """
        axes = {}
        
        # 3D轨迹图
        axes['3d_trajectory'] = self.env_viz.plot_3d_trajectory(
            env.path, env.obstacles, sim_df
        )
        if show_plots:
            plt.show()
        
        # 姿态轨迹
        axes['attitude'] = self.sim_viz.plot_attitude(sim_df)
        if show_plots:
            plt.show()
        
        # 速度轨迹
        axes['velocity'] = self.sim_viz.plot_velocity(sim_df)
        if show_plots:
            plt.show()
        
        # 角速度轨迹
        axes['angular_velocity'] = self.sim_viz.plot_angular_velocity(sim_df)
        if show_plots:
            plt.show()
        
        # 海流数据
        axes['current'] = self.sim_viz.plot_current_data(sim_df)
        if show_plots:
            plt.show()
        
        return axes
    
    def plot_multi_simulation_comparison(self, env, sim_dfs, labels=None, show_plots=True):
        """
        绘制多次仿真对比图表
        
        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 数据标签列表
            show_plots: 是否显示图表
            
        Returns:
            dict: 包含所有图表轴对象的字典
        """
        axes = {}
        
        # 3D轨迹对比
        axes['3d_comparison'] = self.env_viz.plot_multiple_3d_trajectories(
            env.path, env.obstacles, sim_dfs, labels
        )
        if show_plots:
            plt.show()
        
        # 控制输入对比
        axes['control_inputs'] = self.sim_viz.plot_control_inputs(sim_dfs, labels)
        if show_plots:
            plt.show()
        
        # 控制误差对比
        axes['control_errors'] = self.sim_viz.plot_control_errors(sim_dfs, labels)
        if show_plots:
            plt.show()
        
        # 性能分析
        cross_iae, vertical_iae = self.analysis_viz.calculate_and_plot_IAE(sim_dfs, labels)

        return axes

    def plot_interactive_3d_trajectory(self, env, sim_df):
        """
        绘制交互式3D轨迹（需要plotly）

        Args:
            env: 环境对象
            sim_df: 仿真数据DataFrame

        Returns:
            fig: Plotly图形对象，如果plotly不可用则返回None
        """
        if not INTERACTIVE_AVAILABLE:
            print("交互式可视化功能不可用。请安装plotly: pip install plotly")
            return None

        return self.interactive_viz.env_viz.plot_interactive_3d_trajectory(
            env.path, env.obstacles, sim_df
        )

    def plot_interactive_multiple_3d_trajectories(self, env, sim_dfs, labels=None):
        """
        绘制交互式多轨迹对比（需要plotly）

        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 轨迹标签

        Returns:
            fig: Plotly图形对象，如果plotly不可用则返回None
        """
        if not INTERACTIVE_AVAILABLE:
            print("交互式可视化功能不可用。请安装plotly: pip install plotly")
            return None

        return self.interactive_viz.env_viz.plot_multiple_interactive_3d_trajectories(
            env.path, env.obstacles, sim_dfs, labels
        )

    def create_interactive_dashboard(self, env, sim_dfs, labels=None):
        """
        创建交互式分析仪表板（需要plotly）

        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签

        Returns:
            dict: 包含所有交互式图形的字典，如果plotly不可用则返回None
        """
        if not INTERACTIVE_AVAILABLE:
            print("交互式可视化功能不可用。请安装plotly: pip install plotly")
            return None

        return self.interactive_viz.create_comprehensive_dashboard(env, sim_dfs, labels)

    def show_interactive_dashboard(self, env, sim_dfs, labels=None):
        """
        显示交互式分析仪表板（需要plotly）

        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签
        """
        dashboard = self.create_interactive_dashboard(env, sim_dfs, labels)
        if dashboard:
            self.interactive_viz.show_dashboard(dashboard)

    def save_interactive_dashboard(self, env, sim_dfs, labels=None, output_dir="./visualization_output"):
        """
        保存交互式分析仪表板为HTML文件（需要plotly）

        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签
            output_dir: 输出目录
        """
        dashboard = self.create_interactive_dashboard(env, sim_dfs, labels)
        if dashboard:
            self.interactive_viz.save_dashboard_html(dashboard, output_dir)


# 便捷函数保持向后兼容
def plot_3d_environment(path, obstacles, wps_on=True):
    """便捷函数：绘制3D环境"""
    return EnvironmentVisualizer.plot_3d_environment(path, obstacles, wps_on)


def plot_section3_scene(path, obstacles, vessel_position):
    """便捷函数：绘制论文场景图"""
    return EnvironmentVisualizer.plot_section3_scene(path, obstacles, vessel_position)


def axis_equal_3d(ax):
    """便捷函数：调整3D轴比例"""
    return EnvironmentVisualizer.axis_equal_3d(ax)


def update_sensor_readings_with_plots(env):
    """便捷函数：更新传感器读数并绘图"""
    return EnvironmentVisualizer.update_sensor_readings_with_plots(env)


# 交互式可视化便捷函数
def plot_interactive_3d_trajectory(env, sim_df):
    """便捷函数：绘制交互式3D轨迹"""
    if INTERACTIVE_AVAILABLE:
        return plot_interactive_3d(env, sim_df)
    else:
        print("交互式可视化功能不可用。请安装plotly: pip install plotly")
        return None

def plot_interactive_multiple_3d_trajectories(env, sim_dfs, labels=None):
    """便捷函数：绘制交互式多轨迹对比"""
    if INTERACTIVE_AVAILABLE:
        return plot_interactive_multiple_3d(env, sim_dfs, labels)
    else:
        print("交互式可视化功能不可用。请安装plotly: pip install plotly")
        return None

def create_interactive_analysis_dashboard(env, sim_dfs, labels=None):
    """便捷函数：创建交互式分析仪表板"""
    if INTERACTIVE_AVAILABLE:
        return create_full_analysis_dashboard(env, sim_dfs, labels)
    else:
        print("交互式可视化功能不可用。请安装plotly: pip install plotly")
        return None 
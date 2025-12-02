#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交互式可视化模块 (Interactive Visualization Module)

该模块提供基于Plotly的交互式可视化功能，包括：
1. 交互式3D环境和轨迹可视化
2. 增强的性能分析和热力图
3. 多维度对比分析
4. 统计显著性测试可视化

主要功能：
    - InteractiveEnvironmentVisualizer: 交互式3D环境可视化
    - EnhancedAnalysisVisualizer: 增强的性能分析可视化
    - InteractiveUnifiedVisualizer: 统一的交互式可视化接口
"""

import numpy as np
import pandas as pd
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("交互式可视化功能不可用。请安装plotly: pip install plotly")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import List, Dict, Optional, Union, Tuple, Any
import warnings

warnings.filterwarnings('ignore')


class InteractiveEnvironmentVisualizer:
    """交互式3D环境可视化器"""

    @staticmethod
    def plot_interactive_3d_environment(path, obstacles, show_waypoints=True):
        """
        创建交互式3D环境可视化

        Args:
            path: 路径对象
            obstacles: 障碍物列表
            show_waypoints: 是否显示航点

        Returns:
            fig: Plotly图形对象
        """
        fig = go.Figure()

        # 添加路径
        if path and hasattr(path, 'wps') and path.wps is not None:
            wps = path.wps
            fig.add_trace(go.Scatter3d(
                x=wps[:, 0], y=wps[:, 1], z=wps[:, 2],
                mode='lines+markers' if show_waypoints else 'lines',
                line=dict(color='green', width=4),
                marker=dict(size=5, color='green'),
                name='Reference Path',
                hovertemplate='<b>Waypoint</b><br>' +
                            'North: %{x:.1f}m<br>' +
                            'East: %{y:.1f}m<br>' +
                            'Down: %{z:.1f}m<extra></extra>'
            ))

        # 添加障碍物
        if obstacles:
            for i, obstacle in enumerate(obstacles):
                # 创建球体障碍物
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                x = obstacle.r * np.outer(np.cos(u), np.sin(v)) + obstacle.N
                y = obstacle.r * np.outer(np.sin(u), np.sin(v)) + obstacle.E
                z = obstacle.r * np.outer(np.ones(np.size(u)), np.cos(v)) + obstacle.D

                fig.add_trace(go.Surface(
                    x=x, y=y, z=z,
                    opacity=0.6,
                    colorscale='Reds',
                    showscale=False,
                    name=f'Obstacle {i+1}',
                    hovertemplate=f'<b>Obstacle {i+1}</b><br>' +
                                f'Center: ({obstacle.N:.1f}, {obstacle.E:.1f}, {obstacle.D:.1f})<br>' +
                                f'Radius: {obstacle.r:.1f}m<extra></extra>'
                ))

        # 设置布局
        fig.update_layout(
            title='Interactive 3D AUV Environment',
            scene=dict(
                xaxis_title='North [m]',
                yaxis_title='East [m]',
                zaxis_title='Down [m]',
                aspectmode='cube'
            ),
            width=800,
            height=600,
            showlegend=True
        )

        return fig

    @staticmethod
    def plot_interactive_3d_trajectory(path, obstacles, sim_df, show_waypoints=True):
        """
        创建交互式3D轨迹可视化

        Args:
            path: 路径对象
            obstacles: 障碍物列表
            sim_df: 仿真数据DataFrame
            show_waypoints: 是否显示航点

        Returns:
            fig: Plotly图形对象
        """
        # 先创建环境
        fig = InteractiveEnvironmentVisualizer.plot_interactive_3d_environment(
            path, obstacles, show_waypoints
        )

        # 添加AUV轨迹
        fig.add_trace(go.Scatter3d(
            x=sim_df[r"$N$"], y=sim_df[r"$E$"], z=sim_df[r"$D$"],
            mode='lines+markers',
            line=dict(color='orange', width=6),
            marker=dict(size=3, color='orange'),
            name='AUV Trajectory',
            hovertemplate='<b>AUV Position</b><br>' +
                        'Time: %{customdata:.2f}s<br>' +
                        'North: %{x:.2f}m<br>' +
                        'East: %{y:.2f}m<br>' +
                        'Down: %{z:.2f}m<extra></extra>',
            customdata=sim_df['Time']
        ))

        # 添加起点和终点标记
        fig.add_trace(go.Scatter3d(
            x=[sim_df[r"$N$"].iloc[0]],
            y=[sim_df[r"$E$"].iloc[0]],
            z=[sim_df[r"$D$"].iloc[0]],
            mode='markers',
            marker=dict(size=10, color='green', symbol='circle'),
            name='Start Position',
            hovertemplate='<b>Start Position</b><br>' +
                        'North: %{x:.2f}m<br>' +
                        'East: %{y:.2f}m<br>' +
                        'Down: %{z:.2f}m<extra></extra>'
        ))

        fig.add_trace(go.Scatter3d(
            x=[sim_df[r"$N$"].iloc[-1]],
            y=[sim_df[r"$E$"].iloc[-1]],
            z=[sim_df[r"$D$"].iloc[-1]],
            mode='markers',
            marker=dict(size=10, color='red', symbol='x'),
            name='End Position',
            hovertemplate='<b>End Position</b><br>' +
                        'North: %{x:.2f}m<br>' +
                        'East: %{y:.2f}m<br>' +
                        'Down: %{z:.2f}m<extra></extra>'
        ))

        fig.update_layout(title='Interactive 3D AUV Trajectory Analysis')
        return fig

    @staticmethod
    def plot_multiple_interactive_3d_trajectories(path, obstacles, sim_dfs, labels=None):
        """
        创建多条轨迹的交互式3D可视化

        Args:
            path: 路径对象
            obstacles: 障碍物列表
            sim_dfs: 仿真数据DataFrame列表
            labels: 轨迹标签列表

        Returns:
            fig: Plotly图形对象
        """
        # 先创建环境
        fig = InteractiveEnvironmentVisualizer.plot_interactive_3d_environment(
            path, obstacles, show_waypoints=True
        )

        if labels is None:
            labels = [f'Trajectory {i+1}' for i in range(len(sim_dfs))]

        colors = px.colors.qualitative.Set1[:len(sim_dfs)]

        # 添加多条轨迹
        for i, (sim_df, label, color) in enumerate(zip(sim_dfs, labels, colors)):
            fig.add_trace(go.Scatter3d(
                x=sim_df[r"$N$"], y=sim_df[r"$E$"], z=sim_df[r"$D$"],
                mode='lines',
                line=dict(color=color, width=4),
                name=label,
                hovertemplate=f'<b>{label}</b><br>' +
                            'Time: %{customdata:.2f}s<br>' +
                            'North: %{x:.2f}m<br>' +
                            'East: %{y:.2f}m<br>' +
                            'Down: %{z:.2f}m<extra></extra>',
                customdata=sim_df['Time']
            ))

            # 添加起点标记
            fig.add_trace(go.Scatter3d(
                x=[sim_df[r"$N$"].iloc[0]],
                y=[sim_df[r"$E$"].iloc[0]],
                z=[sim_df[r"$D$"].iloc[0]],
                mode='markers',
                marker=dict(size=8, color=color, symbol='circle'),
                name=f'{label} Start',
                showlegend=False,
                hovertemplate=f'<b>{label} Start</b><br>' +
                            'North: %{x:.2f}m<br>' +
                            'East: %{y:.2f}m<br>' +
                            'Down: %{z:.2f}m<extra></extra>'
            ))

        fig.update_layout(title='Interactive Multi-Trajectory Comparison')
        return fig


class EnhancedAnalysisVisualizer:
    """增强的性能分析可视化器"""

    @staticmethod
    def plot_performance_heatmap(sim_dfs, labels=None, metrics=None):
        """
        创建性能热力图

        Args:
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签
            metrics: 要分析的指标列表

        Returns:
            fig: Plotly图形对象
        """
        if labels is None:
            labels = [f'Method {i+1}' for i in range(len(sim_dfs))]

        if metrics is None:
            metrics = ['position_error', 'velocity_error', 'control_effort', 'collision_risk']

        # 计算性能指标
        performance_data = []

        for sim_df, label in zip(sim_dfs, labels):
            metrics_dict = {'Method': label}

            # 位置误差 (假设路径跟踪误差)
            if r"$N$" in sim_df.columns and r"$E$" in sim_df.columns:
                pos_error = np.sqrt(sim_df[r"$N$"]**2 + sim_df[r"$E$"]**2).mean()
                metrics_dict['Position Error'] = pos_error

            # 速度变化率
            if 'u' in sim_df.columns:
                vel_change = np.diff(sim_df['u']).std()
                metrics_dict['Velocity Stability'] = 1.0 / (1.0 + vel_change)  # 归一化

            # 控制努力
            control_cols = ['delta_r', 'delta_s', 'n']
            control_effort = 0
            count = 0
            for col in control_cols:
                if col in sim_df.columns:
                    control_effort += np.abs(sim_df[col]).mean()
                    count += 1
            if count > 0:
                metrics_dict['Control Efficiency'] = 1.0 / (1.0 + control_effort/count)

            # 平滑性指标
            if r"$\psi$" in sim_df.columns:
                heading_smoothness = 1.0 / (1.0 + np.diff(sim_df[r"$\psi$"]).std())
                metrics_dict['Heading Smoothness'] = heading_smoothness

            performance_data.append(metrics_dict)

        # 创建DataFrame
        df = pd.DataFrame(performance_data)
        df = df.set_index('Method')

        # 创建热力图
        fig = px.imshow(
            df.values.T,
            labels=dict(x="Methods", y="Performance Metrics", color="Score"),
            x=df.index,
            y=df.columns,
            aspect="auto",
            color_continuous_scale="RdYlGn"
        )

        # 添加文本注释
        for i, method in enumerate(df.index):
            for j, metric in enumerate(df.columns):
                fig.add_annotation(
                    x=i, y=j,
                    text=f"{df.iloc[i, j]:.3f}",
                    showarrow=False,
                    font=dict(color="black", size=12)
                )

        fig.update_layout(
            title="Algorithm Performance Heatmap",
            width=600,
            height=400
        )

        return fig

    @staticmethod
    def plot_statistical_comparison(sim_dfs, labels=None, metric='position_error'):
        """
        创建统计显著性测试可视化

        Args:
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签
            metric: 要比较的指标

        Returns:
            fig: Plotly图形对象
        """
        if labels is None:
            labels = [f'Method {i+1}' for i in range(len(sim_dfs))]

        # 计算指定指标的数据
        metric_data = []

        for sim_df, label in zip(sim_dfs, labels):
            if metric == 'position_error' and r"$N$" in sim_df.columns:
                data = np.sqrt(sim_df[r"$N$"]**2 + sim_df[r"$E$"]**2)
            elif metric == 'velocity_error' and 'u' in sim_df.columns:
                data = np.abs(sim_df['u'] - sim_df['u'].mean())
            else:
                # 默认使用第一个数值列
                numeric_cols = sim_df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    data = sim_df[numeric_cols[0]]
                else:
                    data = np.random.randn(len(sim_df))  # 占位数据

            for value in data:
                metric_data.append({'Method': label, 'Value': value})

        df = pd.DataFrame(metric_data)

        # 创建箱线图
        fig = px.box(
            df, x='Method', y='Value',
            title=f'Statistical Comparison: {metric.replace("_", " ").title()}',
            points="outliers"
        )

        # 添加统计显著性测试
        methods = df['Method'].unique()
        if len(methods) >= 2:
            # 进行t检验
            method1_data = df[df['Method'] == methods[0]]['Value']
            method2_data = df[df['Method'] == methods[1]]['Value']

            t_stat, p_value = stats.ttest_ind(method1_data, method2_data)

            # 添加统计结果注释
            fig.add_annotation(
                x=0.5, y=0.95,
                xref="paper", yref="paper",
                text=f"t-test p-value: {p_value:.4f}",
                showarrow=False,
                bgcolor="white",
                bordercolor="black",
                borderwidth=1
            )

        return fig

    @staticmethod
    def plot_multidimensional_analysis(sim_dfs, labels=None):
        """
        创建多维度PCA分析图

        Args:
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签

        Returns:
            fig: Plotly图形对象
        """
        if labels is None:
            labels = [f'Method {i+1}' for i in range(len(sim_dfs))]

        # 准备数据
        all_features = []
        all_labels = []

        for sim_df, label in zip(sim_dfs, labels):
            # 选择数值特征
            numeric_cols = sim_df.select_dtypes(include=[np.number]).columns
            features = sim_df[numeric_cols].fillna(0)

            # 取样（避免数据过多）
            sample_size = min(100, len(features))
            if len(features) > sample_size:
                features = features.sample(sample_size, random_state=42)

            all_features.append(features)
            all_labels.extend([label] * len(features))

        # 合并所有特征
        combined_features = pd.concat(all_features, ignore_index=True)

        # 标准化
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(combined_features)

        # PCA降维
        pca = PCA(n_components=3)
        features_pca = pca.fit_transform(features_scaled)

        # 创建3D PCA图
        fig = go.Figure()

        colors = px.colors.qualitative.Set1
        start_idx = 0

        for i, (features, label) in enumerate(zip(all_features, labels)):
            end_idx = start_idx + len(features)

            fig.add_trace(go.Scatter3d(
                x=features_pca[start_idx:end_idx, 0],
                y=features_pca[start_idx:end_idx, 1],
                z=features_pca[start_idx:end_idx, 2],
                mode='markers',
                marker=dict(
                    size=5,
                    color=colors[i % len(colors)],
                    opacity=0.7
                ),
                name=label,
                hovertemplate=f'<b>{label}</b><br>' +
                            'PC1: %{x:.2f}<br>' +
                            'PC2: %{y:.2f}<br>' +
                            'PC3: %{z:.2f}<extra></extra>'
            ))

            start_idx = end_idx

        fig.update_layout(
            title=f'Multidimensional Performance Analysis (PCA)<br>' +
                  f'Explained Variance: {pca.explained_variance_ratio_.sum():.1%}',
            scene=dict(
                xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                zaxis_title=f'PC3 ({pca.explained_variance_ratio_[2]:.1%})'
            ),
            width=800,
            height=600
        )

        return fig


class InteractiveUnifiedVisualizer:
    """统一的交互式可视化接口"""

    def __init__(self):
        self.env_viz = InteractiveEnvironmentVisualizer()
        self.analysis_viz = EnhancedAnalysisVisualizer()

    def create_comprehensive_dashboard(self, env, sim_dfs, labels=None):
        """
        创建综合分析仪表板

        Args:
            env: 环境对象
            sim_dfs: 仿真数据DataFrame列表
            labels: 算法标签

        Returns:
            dict: 包含所有图形的字典
        """
        if labels is None:
            labels = [f'Method {i+1}' for i in range(len(sim_dfs))]

        dashboard = {}

        # 1. 交互式3D轨迹对比
        dashboard['3d_trajectories'] = self.env_viz.plot_multiple_interactive_3d_trajectories(
            env.path, env.obstacles, sim_dfs, labels
        )

        # 2. 性能热力图
        dashboard['performance_heatmap'] = self.analysis_viz.plot_performance_heatmap(
            sim_dfs, labels
        )

        # 3. 统计比较
        dashboard['statistical_comparison'] = self.analysis_viz.plot_statistical_comparison(
            sim_dfs, labels, 'position_error'
        )

        # 4. 多维度分析
        dashboard['multidimensional_analysis'] = self.analysis_viz.plot_multidimensional_analysis(
            sim_dfs, labels
        )

        return dashboard

    def show_dashboard(self, dashboard):
        """显示仪表板"""
        for name, fig in dashboard.items():
            print(f"\n=== {name.replace('_', ' ').title()} ===")
            fig.show()

    def save_dashboard_html(self, dashboard, output_dir="./visualization_output"):
        """将仪表板保存为HTML文件"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        for name, fig in dashboard.items():
            output_path = os.path.join(output_dir, f"{name}.html")
            fig.write_html(output_path)
            print(f"Saved {name} to {output_path}")


# 便捷函数，保持向后兼容性
def plot_interactive_3d(env, sim_df):
    """交互式3D轨迹绘制便捷函数"""
    viz = InteractiveEnvironmentVisualizer()
    return viz.plot_interactive_3d_trajectory(env.path, env.obstacles, sim_df)

def plot_interactive_multiple_3d(env, sim_dfs, labels=None):
    """交互式多轨迹绘制便捷函数"""
    viz = InteractiveEnvironmentVisualizer()
    return viz.plot_multiple_interactive_3d_trajectories(env.path, env.obstacles, sim_dfs, labels)

def plot_performance_analysis(sim_dfs, labels=None):
    """性能分析便捷函数"""
    viz = EnhancedAnalysisVisualizer()
    return viz.plot_performance_heatmap(sim_dfs, labels)

def create_full_analysis_dashboard(env, sim_dfs, labels=None):
    """创建完整分析仪表板的便捷函数"""
    viz = InteractiveUnifiedVisualizer()
    return viz.create_comprehensive_dashboard(env, sim_dfs, labels)
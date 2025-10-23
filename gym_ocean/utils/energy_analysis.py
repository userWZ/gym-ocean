#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
能量分析模块 (Energy Analysis Module)

该模块提供了AUV（自主水下航行器）能量消耗分析和可视化功能。
主要用于评估不同控制策略和路径规划算法的能效性能，支持多回合数据对比分析。

主要功能:
    - 能量数据收集和管理
    - 能效指标计算和分析
    - 多维度能耗可视化
    - 性能报告生成
    - 数据持久化存储

核心类:
    - EnergyAnalyzer: 能量分析器主类
        * 数据收集：记录功率、能量、路径进度等时间序列数据
        * 指标计算：路径效率、时间效率、能耗密度等关键性能指标
        * 可视化：多子图显示功率曲线、累积能耗、效率分布等
        * 报告生成：自动生成结构化的能耗分析报告
        * 数据管理：支持JSON格式的数据保存和加载

分析指标:
    - 总能耗 (Total Energy): 任务完成所需的总能量
    - 平均功率 (Average Power): 任务期间的平均功率消耗
    - 峰值功率 (Max Power): 任务期间的最大功率消耗
    - 路径效率 (Path Efficiency): 单位能耗下的路径进度 [m/J]
    - 时间效率 (Time Efficiency): 单位时间内的路径进度 [m/s]
    - 能耗密度 (Energy Density): 单位路径长度的能耗 [J/m]

可视化内容:
    - 功率随时间变化曲线
    - 累积能量消耗曲线
    - 能耗与路径进度关系图
    - 功率分布直方图
    - 多回合对比分析

使用场景:
    - 强化学习算法能效评估
    - 控制器参数优化
    - 路径规划策略对比
    - AUV设计性能验证
    - 任务规划优化

使用示例:
    # 创建分析器
    analyzer = EnergyAnalyzer()
    
    # 添加回合数据
    analyzer.add_episode_data(
        episode_id="RL_episode_001",
        energy_history=energy_data,
        power_history=power_data,
        path_progress=progress_data,
        actions=action_data,
        timestamps=time_data
    )
    
    # 计算效率指标
    metrics = analyzer.calculate_energy_efficiency("RL_episode_001")
    
    # 生成可视化图表
    fig = analyzer.plot_energy_consumption(["RL_episode_001"])
    
    # 生成分析报告
    report = analyzer.generate_energy_report()

数据格式:
    - energy_history: List[float] - 累积能耗时间序列 [J]
    - power_history: List[float] - 瞬时功率时间序列 [W]  
    - path_progress: List[float] - 路径进度时间序列 [m]
    - actions: List[np.ndarray] - 控制动作时间序列
    - timestamps: List[float] - 时间戳序列 [s]

作者: AUV项目组
创建时间: 2024
最后修改: 2024
版本: 1.0
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple


class EnergyAnalyzer:
    """
    AUV能量消耗分析工具
    
    用于分析和可视化AUV的能量消耗模式
    """
    
    def __init__(self):
        self.energy_data = {}
    
    def add_episode_data(self, episode_id: str, energy_history: List[float], 
                         power_history: List[float], path_progress: List[float],
                         actions: List[np.ndarray], timestamps: List[float]):
        """
        添加一个回合的能量消耗数据
        
        Args:
            episode_id: 回合标识
            energy_history: 能量消耗历史
            power_history: 功率消耗历史
            path_progress: 路径进度历史
            actions: 动作历史
            timestamps: 时间戳历史
        """
        self.energy_data[episode_id] = {
            'energy_history': energy_history,
            'power_history': power_history,
            'path_progress': path_progress,
            'actions': actions,
            'timestamps': timestamps
        }
    
    def calculate_energy_efficiency(self, episode_id: str) -> Dict[str, float]:
        """
        计算能量效率指标
        
        Args:
            episode_id: 回合标识
            
        Returns:
            Dict: 包含各种效率指标的字典
        """
        if episode_id not in self.energy_data:
            return {}
        
        data = self.energy_data[episode_id]
        
        if len(data['energy_history']) == 0:
            return {}
        
        total_energy = data['energy_history'][-1]
        total_time = data['timestamps'][-1] if data['timestamps'] else len(data['energy_history'])
        avg_power = np.mean(data['power_history'])
        max_power = np.max(data['power_history'])
        
        # 路径效率 (每单位能量消耗的路径进度)
        if total_energy > 0 and len(data['path_progress']) > 0:
            path_efficiency = data['path_progress'][-1] / total_energy
        else:
            path_efficiency = 0.0
        
        # 时间效率 (每单位时间的路径进度)
        if total_time > 0 and len(data['path_progress']) > 0:
            time_efficiency = data['path_progress'][-1] / total_time
        else:
            time_efficiency = 0.0
        
        return {
            'total_energy': total_energy,
            'avg_power': avg_power,
            'max_power': max_power,
            'path_efficiency': path_efficiency,
            'time_efficiency': time_efficiency,
            'energy_per_meter': total_energy / max(1, data['path_progress'][-1])
        }
    
    def plot_energy_consumption(self, episode_ids: List[str] = None, 
                               save_path: str = None) -> plt.Figure:
        """
        绘制能量消耗图表
        
        Args:
            episode_ids: 要绘制的回合ID列表，None表示绘制所有
            save_path: 保存路径
            
        Returns:
            plt.Figure: 图表对象
        """
        if episode_ids is None:
            episode_ids = list(self.energy_data.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('AUV Energy Consumption Analysis', fontsize=16)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(episode_ids)))
        
        for i, episode_id in enumerate(episode_ids):
            if episode_id not in self.energy_data:
                continue
            
            data = self.energy_data[episode_id]
            color = colors[i]
            
            # 功率消耗随时间变化
            axes[0, 0].plot(data['timestamps'], data['power_history'], 
                           color=color, label=f'Episode {episode_id}', alpha=0.7)
            
            # 累积能量消耗
            axes[0, 1].plot(data['timestamps'], data['energy_history'], 
                           color=color, label=f'Episode {episode_id}', alpha=0.7)
            
            # 路径进度与能量消耗的关系
            if len(data['path_progress']) > 0:
                axes[1, 0].plot(data['path_progress'], data['energy_history'], 
                               color=color, label=f'Episode {episode_id}', alpha=0.7)
            
            # 功率分布直方图
            axes[1, 1].hist(data['power_history'], bins=20, alpha=0.5, 
                           color=color, label=f'Episode {episode_id}')
        
        axes[0, 0].set_title('Power Consumption Over Time')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Power (W)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Cumulative Energy Consumption')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Energy (J)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('Energy vs Path Progress')
        axes[1, 0].set_xlabel('Path Progress (m)')
        axes[1, 0].set_ylabel('Energy (J)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_title('Power Distribution')
        axes[1, 1].set_xlabel('Power (W)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def generate_energy_report(self, episode_ids: List[str] = None) -> str:
        """
        生成能量消耗报告
        
        Args:
            episode_ids: 要分析的回合ID列表，None表示分析所有
            
        Returns:
            str: 报告文本
        """
        if episode_ids is None:
            episode_ids = list(self.energy_data.keys())
        
        report = "=== AUV Energy Consumption Report ===\n\n"
        
        for episode_id in episode_ids:
            if episode_id not in self.energy_data:
                continue
            
            efficiency_metrics = self.calculate_energy_efficiency(episode_id)
            
            report += f"Episode {episode_id}:\n"
            report += f"  Total Energy: {efficiency_metrics.get('total_energy', 0):.2f} J\n"
            report += f"  Average Power: {efficiency_metrics.get('avg_power', 0):.2f} W\n"
            report += f"  Max Power: {efficiency_metrics.get('max_power', 0):.2f} W\n"
            report += f"  Path Efficiency: {efficiency_metrics.get('path_efficiency', 0):.4f} m/J\n"
            report += f"  Time Efficiency: {efficiency_metrics.get('time_efficiency', 0):.4f} m/s\n"
            report += f"  Energy per Meter: {efficiency_metrics.get('energy_per_meter', 0):.2f} J/m\n\n"
        
        return report
    
    def save_energy_data(self, filepath: str):
        """
        保存能量数据到文件
        
        Args:
            filepath: 文件路径
        """
        import json
        
        # 转换numpy数组为列表以便JSON序列化
        serializable_data = {}
        for episode_id, data in self.energy_data.items():
            serializable_data[episode_id] = {
                'energy_history': [float(x) for x in data['energy_history']],
                'power_history': [float(x) for x in data['power_history']],
                'path_progress': [float(x) for x in data['path_progress']],
                'actions': [action.tolist() if hasattr(action, 'tolist') else action for action in data['actions']],
                'timestamps': [float(x) for x in data['timestamps']]
            }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_data, f, indent=2)
    
    def load_energy_data(self, filepath: str):
        """
        从文件加载能量数据
        
        Args:
            filepath: 文件路径
        """
        import json
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for episode_id, episode_data in data.items():
            self.energy_data[episode_id] = {
                'energy_history': episode_data['energy_history'],
                'power_history': episode_data['power_history'],
                'path_progress': episode_data['path_progress'],
                'actions': [np.array(action) if isinstance(action, list) else action for action in episode_data['actions']],
                'timestamps': episode_data['timestamps']
            } 
"""
EnergyMonitor - Handles energy consumption tracking and efficiency calculations

注意：
- EnergyMonitor 只做统计和 reward 辅助，不直接终止 episode。
- 核心环境已去除 Safe-RL cost；如果需要能量约束，应在外部 wrapper 或算法侧
  读取 info/energy state 后自行计算 cost。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...config import Config


class EnergyMonitor:
    """
    管理能量消耗的跟踪和效率计算

    负责:
    - 功率消耗计算
    - 总能量消耗跟踪
    - 能量效率评估
    - 能量历史记录
    """

    def __init__(self, config: 'Config'):
        """
        初始化能量监控器

        Args:
            config: Config 实例
        """
        self.enable_energy_constraint = config.energy_enabled
        energy_cfg = config.reward_configs.get('energy', {})
        self.energy_penalty_coeff = energy_cfg.get(
            'penalty_coefficient', 0.1
        )
        self.efficiency_reward_coeff = energy_cfg.get(
            'efficiency_coefficient', 0.05
        )

        # 能量状态
        self.energy_consumption = 0.0       # 当前功率消耗
        self.total_energy_consumed = 0.0    # 总能量消耗
        self.energy_efficiency = 0.0        # 能量效率
        self.energy_history = []            # 能量消耗历史

    def reset(self):
        """重置能量监控状态"""
        self.energy_consumption = 0.0
        self.total_energy_consumed = 0.0
        self.energy_efficiency = 0.0
        self.energy_history = []

    def update(self, vessel, path_progress, path_length):
        """
        更新能量消耗信息

        Args:
            vessel: AUV对象（需要有power_consumption和total_energy_consumed属性）
            path_progress: 当前路径进度
            path_length: 路径总长度
        """
        if not self.enable_energy_constraint:
            return

        # 从vessel获取能量消耗信息
        # vehicle 是真实能量状态的来源；EnergyMonitor 只缓存快照，便于 info
        # 和 observation/reward 读取。
        self.energy_consumption = vessel.power_consumption
        self.total_energy_consumed = vessel.total_energy_consumed
        self.energy_history.append(self.total_energy_consumed)

        # 计算能量效率 (基于路径进度和能量消耗)
        if path_length > 0 and self.total_energy_consumed > 0:
            # path_progress 是弧长/时间/误差等任务定义的 progress；只有
            # reference_length > 0 的路径/轨迹任务才计算可解释的效率。
            progress_ratio = path_progress / max(1, path_length)
            self.energy_efficiency = progress_ratio / (self.total_energy_consumed / 1000)
        else:
            self.energy_efficiency = 0.0

    def compute_power_consumption(self, action):
        """
        计算功率消耗

        Args:
            action: 动作向量 [推力, 舵角, 升降舵角]

        Returns:
            float: 功率消耗 (W)
        """
        thrust = action[0]
        control_effort = np.linalg.norm(action[1:])

        # 这是一个 lightweight fallback/估算模型；真实车辆能耗优先读取 vessel。
        base_power = 50.0
        propulsion_power = thrust**2 * 100.0
        control_power = control_effort**2 * 20.0

        return base_power + propulsion_power + control_power

    def calculate_energy_reward(self):
        """
        计算能量消耗相关的奖励

        Returns:
            float: 能量奖励值
        """
        if not self.enable_energy_constraint:
            return 0.0

        # 基于当前功率消耗的惩罚
        power_penalty = (self.energy_consumption / 100.0) ** 2 * self.energy_penalty_coeff

        # 基于能量效率的奖励
        # energy_efficiency 越高说明同等能耗下完成更多参考进度。
        efficiency_reward = self.energy_efficiency * self.efficiency_reward_coeff

        # 总能量奖励
        energy_reward = efficiency_reward - power_penalty

        return energy_reward

    def get_current_power(self):
        """返回当前功率消耗"""
        return self.energy_consumption

    def get_total_energy(self):
        """返回总能量消耗"""
        return self.total_energy_consumed

    def get_energy_efficiency(self):
        """返回能量效率"""
        return self.energy_efficiency

    def get_energy_history(self):
        """返回能量消耗历史"""
        return self.energy_history

    def get_energy_stats(self):
        """
        返回能量统计信息

        Returns:
            dict: 包含能量相关统计数据的字典
        """
        return {
            'current_power': self.energy_consumption,
            'total_energy': self.total_energy_consumed,
            'energy_efficiency': self.energy_efficiency,
            'average_power': np.mean(self.energy_history) if self.energy_history else 0.0,
            'peak_power': max(self.energy_history) if self.energy_history else 0.0
        }

"""
Energy efficient mission scenario.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class EnergyEfficientScenario(BaseScenario):
    """
    能效优化任务场景：强调控制惩罚，鼓励节能航行
    """

    # 场景元数据
    name = "energy_efficient"
    category = "missions"
    description = "Mission emphasizing energy efficiency"
    difficulty = 3

    def generate(self) -> ScenarioConfig:
        """
        生成能效优化场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        config = self.create_basic_scenario()

        # 增加控制惩罚权重，鼓励节能
        config.penalize_control = 5.0

        # 设置更长的路径，测试能效
        config.n_waypoints = 10

        # 添加少量障碍物
        self.add_obstacles_on_path(config, 3)

        # 添加场景特定元数据
        config.metadata['mission_type'] = 'energy_efficient'
        config.metadata['control_penalty'] = config.penalize_control
        config.metadata['success_metric'] = 'total_energy_used'

        return config
"""
Beginner scenario: Basic path following without obstacles or currents.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig


class BeginnerScenario(BaseScenario):
    """
    初学者场景：只有基本的路径跟踪，没有障碍物和海流
    """

    # 场景元数据
    name = "beginner"
    category = "training"
    description = "Basic path following without obstacles"
    difficulty = 1

    def generate(self) -> ScenarioConfig:
        """
        生成初学者场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        config = self.create_basic_scenario()
        return config
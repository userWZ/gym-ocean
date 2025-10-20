"""
Horizontal test scenario for testing horizontal movement.
"""

import numpy as np
from ..base import BaseScenario, ScenarioConfig
from gym_ocean.objects.QPMI import QPMI


class HorizontalTestScenario(BaseScenario):
    """
    水平测试场景：测试AUV的水平运动能力
    """

    # 场景元数据
    name = "horizontal"
    category = "test"
    description = "Test scenario for horizontal movement only"
    difficulty = 1

    def generate(self) -> ScenarioConfig:
        """
        生成水平测试场景配置

        Returns:
            ScenarioConfig: 场景配置对象
        """
        config = ScenarioConfig()

        # 创建水平路径（深度保持不变）
        depth = -25.0
        waypoints = np.array([
            [0.0, 0.0, depth],
            [50.0, 0.0, depth],
            [100.0, 50.0, depth],
            [50.0, 100.0, depth],
            [0.0, 50.0, depth]
        ])

        # 创建路径
        config.path = QPMI(waypoints)

        # 设置初始状态
        config.initial_state = np.zeros(12)
        config.initial_state[0:3] = waypoints[0]  # 起始位置为第一个航点
        config.initial_state[6] = 1.0  # 初始速度

        # 设置航点数量
        config.n_waypoints = len(waypoints)

        # 添加测试元数据
        config.metadata['test_type'] = 'horizontal'
        config.metadata['constant_depth'] = depth

        return config
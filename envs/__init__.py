"""
AUV Gym环境模块

包含AUV相关的强化学习环境：
- PathColav3d: 标准AUV路径跟踪环境
"""

# 主环境类
from .pathcolav3d import PathColav3d

# 场景系统 - 单独导入以避免循环引用
from .scenarios.base import ScenarioConfig
from .scenarios.scenario_generator import ScenarioGenerator

__all__ = [
    'PathColav3d',
    'ScenarioGenerator',
    'ScenarioConfig',
]
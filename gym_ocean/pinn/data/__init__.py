"""
PINN 数据模块

包含:
- sampler: 训练采样点生成
- preprocessor: 数据预处理（归一化、仿真数据生成）
"""

from .sampler import TrainingSampler
from .preprocessor import DataPreprocessor, SimulationDataGenerator

__all__ = [
    "TrainingSampler",
    "DataPreprocessor",
    "SimulationDataGenerator",
]

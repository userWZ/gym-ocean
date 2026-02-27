"""
PINN (Physics-Informed Neural Networks) 模块

用于洋流场预测的物理信息神经网络，结合Navier-Stokes方程物理约束。

模块结构:
- models/: 网络架构和损失函数
- data/: 数据采样和预处理
- training/: 训练流程
- ocean_predictor.py: 统一预测接口
"""

from .ocean_predictor import OceanPredictor
from .models import FlowFieldPINN
from .training import PINNTrainer

__all__ = [
    "OceanPredictor",
    "FlowFieldPINN",
    "PINNTrainer",
]

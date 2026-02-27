"""
PINN 模型模块

包含:
- FlowFieldPINN: 3D不可压缩流场PINN网络
- losses: PDE损失函数（Navier-Stokes, 连续性方程等）
"""

from .flow_field_pinn import FlowFieldPINN
from .losses import NavierStokesLoss, ContinuityLoss, DataLoss, BoundaryLoss

__all__ = [
    "FlowFieldPINN",
    "NavierStokesLoss",
    "ContinuityLoss",
    "DataLoss",
    "BoundaryLoss",
]

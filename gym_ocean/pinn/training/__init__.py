"""
PINN 训练模块

包含:
- PINNTrainer: 训练流程管理（Adam + L-BFGS两阶段优化）
"""

from .trainer import PINNTrainer

__all__ = [
    "PINNTrainer",
]

"""
PINN (Physics-Informed Neural Networks) 模块

包含基于浅水方程 (SWE) 的潮流场重建与预测相关组件。
"""

# 旧版 N-S 模型 (保留以防其他地方使用)
from .ocean_predictor import OceanPredictor
from .models.flow_field_pinn import FlowFieldPINN
from .training.trainer import PINNTrainer

# 新版 SWE 分潮模型
from .models.tidal_pinn import TidalPINN
from .models.swe_losses import SWECompositeLoss
from .tidal_predictor import TidalPredictor
from .training.tidal_trainer import TidalPINNTrainer

# 数据生成与采样
from .data.tidal_generator import TidalCurrentGenerator, TidalRegionConfig
from .data.sparse_sampler import SparseBuoySampler

__all__ = [
    # 原有
    "OceanPredictor",
    "FlowFieldPINN",
    "PINNTrainer",
    
    # 新版 Tidal PINN
    "TidalPINN",
    "SWECompositeLoss",
    "TidalPredictor",
    "TidalPINNTrainer",
    "TidalCurrentGenerator",
    "TidalRegionConfig",
    "SparseBuoySampler",
]

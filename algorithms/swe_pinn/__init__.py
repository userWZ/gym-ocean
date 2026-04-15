"""
SWE-PINN 算法模块

浅水方程约束的 PINN 潮流场重建与路径规划。
"""
from .models.tidal_pinn import TidalPINN
from .models.swe_losses import SWECompositeLoss
from .tidal_predictor import TidalPredictor
from .training.tidal_trainer import TidalPINNTrainer
from .data.tidal_generator import TidalCurrentGenerator, TidalRegionConfig
from .data.sparse_sampler import SparseBuoySampler

__all__ = [
    "TidalPINN", "SWECompositeLoss",
    "TidalPredictor", "TidalPINNTrainer",
    "TidalCurrentGenerator", "TidalRegionConfig",
    "SparseBuoySampler",
]

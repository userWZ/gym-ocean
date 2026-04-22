"""Neural components for SWE-PINN experiments."""

from .swe_losses import SWECompositeLoss
from .tidal_pinn import TidalPINN

__all__ = ["SWECompositeLoss", "TidalPINN"]

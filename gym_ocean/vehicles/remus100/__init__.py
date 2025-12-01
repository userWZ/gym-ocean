"""
Remus 100 AUV implementation based on Fossen's model.

This module implements the Remus 100 AUV based on:
- T. I. Fossen (2021). Handbook of Marine Craft Hydrodynamics and Motion Control.
- B. Allen et al. (2000). Propulsion system performance enhancements on REMUS AUVs.

Physical Specifications:
    - Length: 1.6 m
    - Diameter: 0.19 m
    - Mass: ~31.9 kg
    - Max speed: 2.5 m/s @ 1525 rpm
"""

from .remus100 import Remus100
from .remus100_config import Remus100Config
from .remus100_dynamics import Remus100Dynamics
from .remus100_actuators import Remus100Actuators

__all__ = [
    'Remus100',
    'Remus100Config',
    'Remus100Dynamics',
    'Remus100Actuators',
]


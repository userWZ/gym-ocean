"""
NTNU AUV model (from gym_auv).

This model is designed for RL training with simpler dynamics
compared to the high-fidelity Remus100 model.

Key features:
- Simpler thrust model (direct force input)
- Larger control surface angles (30° vs 15°)
- Slightly positive buoyancy
- Low-pass filtered actuators
"""

from .ntnu import NTNU
from .ntnu_config import NTNUConfig
from .ntnu_dynamics import NTNUDynamics
from .ntnu_actuators import NTNUActuators, NTNUEnergyModel

__all__ = [
    'NTNU',
    'NTNUConfig',
    'NTNUDynamics',
    'NTNUActuators',
    'NTNUEnergyModel',
]

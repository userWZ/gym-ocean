"""
Vehicle models for gym-ocean.

This module provides implementations of various underwater vehicles
with their specific dynamics, kinematics, and actuator systems.

Available Models:
    - Remus100: High-fidelity Remus 100 AUV (Fossen's model)
"""

from .remus100 import (
    Remus100,
    Remus100Config,
    Remus100Dynamics,
    Remus100Actuators,
)

__all__ = [
    'Remus100',
    'Remus100Config',
    'Remus100Dynamics',
    'Remus100Actuators',
]


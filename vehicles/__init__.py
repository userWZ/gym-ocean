"""
Vehicle models for gym-ocean.

This module provides implementations of various underwater vehicles
with their specific dynamics, kinematics, and actuator systems.
"""

from .auv import AUV, AUVConfig

__all__ = [
    'AUV',
    'AUVConfig',
]


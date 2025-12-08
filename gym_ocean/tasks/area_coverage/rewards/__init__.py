"""
Reward components for Area Coverage task.
"""

from .coverage import CoverageReward
from .efficiency import CoverageEfficiencyReward

__all__ = [
    'CoverageReward',
    'CoverageEfficiencyReward',
]

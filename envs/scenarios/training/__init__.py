"""
Training scenarios with progressive difficulty levels.
"""

from .beginner import BeginnerScenario
from .intermediate import IntermediateScenario
from .proficient import ProficientScenario
from .advanced import AdvancedScenario
from .expert import ExpertScenario

__all__ = [
    'BeginnerScenario',
    'IntermediateScenario',
    'ProficientScenario',
    'AdvancedScenario',
    'ExpertScenario',
]
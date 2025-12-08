"""
Area Coverage Task module.

Provides the AreaCoveragePrimaryTask and related reward components
for training AUV to perform complete area coverage.
"""

from .task import AreaCoveragePrimaryTask
from .coverage_map import CoverageMap

__all__ = [
    'AreaCoveragePrimaryTask',
    'CoverageMap',
]

"""Residual RL components: baseline controller adapters, wrapper, and gating."""

from .baseline_adapters import (
    BaselineController,
    PIDBaselineController,
    LOSPIDBaselineController,
    HoverPIDBaselineController,
    HoverLQRBaselineController,
    TrajectoryTrackingBaselineController,
    DockingPIDBaselineController,
    create_baseline_controller,
)
from .wrapper import ResidualRLWrapper, AdaptiveResidualRLWrapper, wrap_residual_rl
from .gating import GatingNetwork, AdaptiveResidualExtractor

__all__ = [
    'BaselineController',
    'PIDBaselineController',
    'LOSPIDBaselineController',
    'HoverPIDBaselineController',
    'HoverLQRBaselineController',
    'TrajectoryTrackingBaselineController',
    'DockingPIDBaselineController',
    'create_baseline_controller',
    'ResidualRLWrapper',
    'AdaptiveResidualRLWrapper',
    'wrap_residual_rl',
    'GatingNetwork',
    'AdaptiveResidualExtractor',
]

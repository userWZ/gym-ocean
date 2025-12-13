"""
Environment component modules for PathColav3d

These modules extract functionality from the main environment class
to improve code organization and maintainability.
"""

from .observation_manager import ObservationManager, ObservationNormalizationConfig
from .sensor_system import SensorSystem
from .energy_monitor import EnergyMonitor
from .reward_calculator import RewardCalculator
from .constraint_evaluator import ConstraintEvaluator
from .sonar_feature_extractor import SonarFeatureExtractor, SonarFeatureConfig
from .auto_thrust_controller import AutoThrustController, ThrustControlMode
from .termination_tracker import TerminationTracker, TerminationReason, TerminationInfo

__all__ = [
    'ObservationManager',
    'ObservationNormalizationConfig',
    'SensorSystem',
    'EnergyMonitor',
    'RewardCalculator',
    'ConstraintEvaluator',
    'SonarFeatureExtractor',
    'SonarFeatureConfig',
    'AutoThrustController',
    'ThrustControlMode',
    'TerminationTracker',
    'TerminationReason',
    'TerminationInfo',
]
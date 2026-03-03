"""
Environment component modules for PathColav3d

These modules extract functionality from the main environment class
to improve code organization and maintainability.
"""

from .sensor_system import SensorSystem
from .energy_monitor import EnergyMonitor
from .reward_calculator import RewardCalculator
from .constraint_evaluator import ConstraintEvaluator
from .sonar_feature_extractor import SonarFeatureExtractor, SonarFeatureConfig
from .auto_thrust_controller import AutoThrustController, ThrustControlMode
from .termination_tracker import TerminationTracker, TerminationReason, TerminationInfo
from .navigation import (
    PathFollower,
    WaypointManager,
    TrajectoryTracker,
    Trajectory,
    create_constant_velocity_trajectory,
)
from .observation_utils import (
    NormalizationConfig,
    DEFAULT_NORM,
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_heading_errors,
    normalize_energy_state,
    downsample_sonar,
    process_sonar,
)
from .path_generator import PathGenerator
from .obstacles import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
    create_obstacles_on_path,
    create_random_obstacles,
)
from .obstacle_generator import ObstacleGenerator

__all__ = [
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
    # Navigation components
    'PathFollower',
    'WaypointManager',
    'TrajectoryTracker',
    'Trajectory',
    'create_constant_velocity_trajectory',
    'PathGenerator',
    # Obstacles
    'Obstacle',
    'MovingObstacle',
    'MovementPattern',
    'create_obstacles_on_path',
    'create_random_obstacles',
    'ObstacleGenerator',
]
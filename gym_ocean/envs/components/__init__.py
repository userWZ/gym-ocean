"""
Environment component modules.

Subpackages:
    navigation/   — runtime path tracking (PathFollower, PathProgressTracker, …)
    generation/   — path & waypoint generation (PathGenerator, …)
    obstacles/    — obstacle models & generation (Obstacle, ObstacleGenerator, …)
    observation/  — observation building & sensors (SensorSystem, observation_utils, …)
    safety/       — collision, termination, constraints (CollisionDetector, …)

Standalone modules:
    auto_thrust_controller  — AutoThrustController, ThrustControlMode
    energy_monitor          — EnergyMonitor
    reward_calculator       — RewardCalculator
"""

# --- Standalone modules (kept at top level) ---
from .auto_thrust_controller import AutoThrustController, ThrustControlMode
from .energy_monitor import EnergyMonitor
from .reward_calculator import RewardCalculator

# --- navigation/ ---
from .navigation import (
    PathFollower,
    PathProgressTracker,
    TrajectoryTracker,
)

# --- generation/ ---
from .generation import (
    PathGenerator,
    Trajectory,
)
from .generation.waypoint_generator import (
    generate_waypoints,
    generate_terrain_following_waypoints,
    WaypointConfig,
)

# --- obstacles/ ---
from .obstacles import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
    create_obstacles_on_path,
    create_random_obstacles,
    ObstacleGenerator,
)

# --- observation/ ---
from .observation import (
    SensorSystem,
    SonarFeatureExtractor,
    SonarFeatureConfig,
    NormalizationConfig,
    DEFAULT_NORM,
    normalize_vehicle_state,
    normalize_current_velocity,
    normalize_heading_errors,
    normalize_energy_state,
    downsample_sonar,
    process_sonar,
)

# --- safety/ ---
from .safety import (
    CollisionDetector,
    TerminationTracker,
    TerminationReason,
    TerminationInfo,
    ConstraintEvaluator,
)

__all__ = [
    # Standalone
    'AutoThrustController',
    'ThrustControlMode',
    'EnergyMonitor',
    'RewardCalculator',
    # Navigation
    'PathFollower',
    'PathProgressTracker',
    'TrajectoryTracker',
    # Generation
    'Trajectory',
    'PathGenerator',
    'generate_waypoints',
    'generate_terrain_following_waypoints',
    'WaypointConfig',
    # Obstacles
    'Obstacle',
    'MovingObstacle',
    'MovementPattern',
    'create_obstacles_on_path',
    'create_random_obstacles',
    'ObstacleGenerator',
    # Observation
    'SensorSystem',
    'SonarFeatureExtractor',
    'SonarFeatureConfig',
    'NormalizationConfig',
    'DEFAULT_NORM',
    'normalize_vehicle_state',
    'normalize_current_velocity',
    'normalize_heading_errors',
    'normalize_energy_state',
    'downsample_sonar',
    'process_sonar',
    # Safety
    'CollisionDetector',
    'TerminationTracker',
    'TerminationReason',
    'TerminationInfo',
    'ConstraintEvaluator',
]

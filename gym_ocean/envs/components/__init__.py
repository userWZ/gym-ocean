"""
Environment component modules.

Subpackages:
    navigation/   — runtime path tracking (PathFollower, PathProgressTracker, …)
    generation/   — path & waypoint generation (PathGenerator, …)
    obstacles/    — obstacle models & generation (Obstacle, ObstacleGenerator, …)
    observation/  — FLS, observation normalization utilities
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
    TerrainProgressTracker,
    TerrainRouteProfile,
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
    generate_terrain_following_xy_waypoints,
    generate_chain_waypoints,
)

# --- obstacles/ ---
from .obstacles import (
    Obstacle,
    MovingObstacle,
    MovementPattern,
    CapsuleObstacle,
    CylinderObstacle,
    create_obstacles_on_path,
    create_random_obstacles,
    ObstacleGenerator,
)

# --- observation/ ---
from .observation import (
    FLS,
    FLSConfig,
    ObsBounds,
    ObsSegment,
    unbounded,
    nonneg_unbounded,
    PhysicalRanges,
    DEFAULT_RANGES,
    build_vehicle_state,
    build_current_observation,
    build_fls_observation,
    build_dvl_observation,
    build_heading_errors,
    build_energy_state,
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
    'TerrainProgressTracker',
    'TerrainRouteProfile',
    'TrajectoryTracker',
    # Generation
    'Trajectory',
    'PathGenerator',
    'generate_waypoints',
    'generate_terrain_following_waypoints',
    'generate_terrain_following_xy_waypoints',
    'generate_chain_waypoints',
    # Obstacles
    'Obstacle',
    'MovingObstacle',
    'MovementPattern',
    'CapsuleObstacle',
    'CylinderObstacle',
    'create_obstacles_on_path',
    'create_random_obstacles',
    'ObstacleGenerator',
    # Observation
    'FLS',
    'FLSConfig',
    'ObsBounds',
    'PhysicalRanges',
    'DEFAULT_RANGES',
    'build_vehicle_state',
    'build_current_observation',
    'build_fls_observation',
    'build_dvl_observation',
    'build_heading_errors',
    'build_energy_state',
    'ObsSegment',
    'unbounded',
    'nonneg_unbounded',
    # Safety
    'CollisionDetector',
    'TerminationTracker',
    'TerminationReason',
    'TerminationInfo',
    'ConstraintEvaluator',
]

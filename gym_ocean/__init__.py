"""
Gym-Ocean: Gymnasium environment for underwater vehicle navigation

A modular, professional-quality reinforcement learning environment
for training autonomous underwater vehicles (AUVs) in 3D path following
and obstacle avoidance tasks.
"""

__version__ = "0.1.0.dev0"  # Development version

# Import configuration
from .config import get_default_config, get_scenario_config

# Import scenario utilities
from .envs.scenarios.registry import get_scenario

# Import main environment
from .envs.auv_env import AUVEnv

# Import core abstractions
try:
    from .core.base_env import BaseOceanEnv
    from .core.task import Task, TaskResult
    from .core.vehicle import Vehicle
    from .core.physics_engine import PhysicsEngine
    _CORE_AVAILABLE = True
except ImportError:
    _CORE_AVAILABLE = False

# Import new architecture components
try:
    from .vehicles import AUV, AUVConfig
    from .envs.tasks import (
        PathFollowingTask,
        ObstacleAvoidanceTask,
        EnergyEfficiencyTask,
        TrajectoryTrackingTask,
    )
    from .navigation import PathFollower, WaypointManager, TrajectoryTracker, Trajectory
    from .simulation import (
        AnalyticalPhysicsEngine,
        EpisodeManager,
        RK45Integrator,
    )
    _NEW_ARCH_AVAILABLE = True
except ImportError:
    _NEW_ARCH_AVAILABLE = False
    AUV = None
    AUVConfig = None

# Register Gymnasium environments
try:
    from gymnasium.envs.registration import register
    
    # Get default configuration
    default_config = get_default_config()
    
    # Import scenario registry to discover all scenarios
    from .envs.scenarios import list_scenarios
    
    # Define available task types
    TASK_TYPES = {
        'PathFollowing': 'path_following',
        'ObstacleAvoidance': 'obstacle_avoidance',
        'EnergyEfficiency': 'energy_efficiency',
        'TrajectoryTracking': 'trajectory_tracking',
    }
    
    # Register Task × Scenario matrix of environments
    for task_name, task_type in TASK_TYPES.items():
        for scenario_name in list_scenarios():
            # Register: Ocean-{TaskName}-{scenario}-v0
            # Example: Ocean-PathFollowing-beginner-v0
            register(
                id=f'Ocean-{task_name}-{scenario_name}-v0',
                entry_point='gym_ocean.envs:AUVEnv',
                kwargs={
                    'config': default_config,
                    'task_type': task_type,
                    'scenario': scenario_name
                },
                max_episode_steps=2000,
            )
        
        # Register task-only environments (with default scenario)
        # Example: Ocean-PathFollowing-v0
        register(
            id=f'Ocean-{task_name}-v0',
            entry_point='gym_ocean.envs:AUVEnv',
            kwargs={
                'config': default_config,
                'task_type': task_type,
                'scenario': 'beginner'  # Default scenario
            },
            max_episode_steps=2000,
        )
    
    # Register backward-compatible scenario-based environments (PathFollowing task)
    for scenario_name in list_scenarios():
        register(
            id=f'Ocean-{scenario_name}-v0',
            entry_point='gym_ocean.envs:AUVEnv',
            kwargs={
                'config': default_config,
                'task_type': 'path_following',
                'scenario': scenario_name
            },
            max_episode_steps=2000,
        )
    
    # Register main environment with default task and scenario
    register(
        id='AUV-v0',
        entry_point='gym_ocean.envs:AUVEnv',
        kwargs={
            'config': default_config,
            'task_type': 'path_following',
            'scenario': 'beginner'
        },
        max_episode_steps=2000,
    )
except Exception as e:
    print(f"Warning: Could not register Gymnasium environments: {e}")

# Define exports
__all__ = [
    # Version
    '__version__',

    # Main environment
    'AUVEnv',

    # Configuration
    'get_default_config',
    'get_scenario_config',
    'get_scenario',
    'list_scenarios',
]

# Add new architecture exports if available
if _NEW_ARCH_AVAILABLE:
    __all__.extend([
        'AUV',
        'AUVConfig',
        'PathFollowingTask',
        'ObstacleAvoidanceTask',
        'EnergyEfficiencyTask',
        'TrajectoryTrackingTask',
        'PathFollower',
        'WaypointManager',
        'TrajectoryTracker',
        'Trajectory',
        'AnalyticalPhysicsEngine',
        'EpisodeManager',
        'RK45Integrator',
    ])

if _CORE_AVAILABLE:
    __all__.extend([
        'BaseOceanEnv',
        'Task',
        'TaskResult',
        'Vehicle',
        'PhysicsEngine',
    ])

"""
Gym-Ocean: Gymnasium environment for underwater vehicle navigation

A modular, professional-quality reinforcement learning environment
for training autonomous underwater vehicles (AUVs) in 3D path following
and obstacle avoidance tasks.
"""

__version__ = "0.1.0.dev0"  # Development version

# Import configuration
from .config import get_default_config, get_scenario_config

# Import new environment
from .envs.ocean_navigation_env import OceanNavigationEnv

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
    )
    from .navigation import PathTracker, WaypointManager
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
    
    # Register all discovered scenarios as individual environments
    for scenario_name in list_scenarios():
        # Register with scenario name directly using new OceanNavigationEnv
        register(
            id=f'Ocean-{scenario_name}-v0',
            entry_point='gym_ocean.envs:OceanNavigationEnv',
            kwargs={'config': default_config, 'scenario': scenario_name},
            max_episode_steps=2000,
        )
    
    # Register main environment
    register(
        id='OceanNavigation-v0',
        entry_point='gym_ocean.envs:OceanNavigationEnv',
        kwargs={'config': default_config},
        max_episode_steps=2000,
    )
except Exception as e:
    print(f"Warning: Could not register Gymnasium environments: {e}")

# Define exports
__all__ = [
    # Version
    '__version__',
    
    # Main environment
    'OceanNavigationEnv',
    
    # Configuration
    'get_default_config',
    'get_scenario_config',
]

# Add new architecture exports if available
if _NEW_ARCH_AVAILABLE:
    __all__.extend([
        'AUV',
        'AUVConfig',
        'PathFollowingTask',
        'ObstacleAvoidanceTask',
        'EnergyEfficiencyTask',
        'PathTracker',
        'WaypointManager',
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

"""
Gym-Ocean: Gymnasium environment for underwater vehicle navigation

A modular, professional-quality reinforcement learning environment
for training autonomous underwater vehicles (AUVs) in 3D path following
and obstacle avoidance tasks.
"""

__version__ = "0.1.0"

# Import configuration first
from gym_ocean.config import get_default_config, get_scenario_config

# Import main environment classes
from gym_ocean.envs.pathcolav3d import PathColav3d  # Legacy support

# Import core abstractions (if needed by users)
try:
    from gym_ocean.core.base_env import BaseOceanEnv
    from gym_ocean.core.task import Task, TaskResult
    from gym_ocean.core.vehicle import Vehicle
    from gym_ocean.core.physics_engine import PhysicsEngine
    _CORE_AVAILABLE = True
except ImportError:
    _CORE_AVAILABLE = False

# Import new architecture components (if needed)
try:
    from gym_ocean.envs.ocean_navigation_env import OceanNavigationEnv
    from gym_ocean.vehicles import AUV, AUVConfig
    from gym_ocean.envs.tasks import (
        PathFollowingTask,
        ObstacleAvoidanceTask,
        EnergyEfficiencyTask,
    )
    from gym_ocean.navigation import PathTracker, WaypointManager
    from gym_ocean.simulation import (
        AnalyticalPhysicsEngine,
        EpisodeManager,
        RK45Integrator,
    )
    _NEW_ARCH_AVAILABLE = True
except ImportError:
    _NEW_ARCH_AVAILABLE = False
    OceanNavigationEnv = None
    AUV = None
    AUVConfig = None

# Register Gymnasium environments
try:
    from gymnasium.envs.registration import register
    
    # Get default configuration
    default_config = get_default_config()
    
    # Import scenario registry to discover all scenarios
    from gym_ocean.envs.scenarios import list_scenarios
    
    # Register all discovered scenarios as individual environments
    for scenario_name in list_scenarios():
        # Register with scenario name directly
        register(
            id=f'Ocean-{scenario_name}-v0',
            entry_point='gym_ocean.envs:PathColav3d',
            kwargs={'env_config': default_config, 'scenario': scenario_name},
            max_episode_steps=2000,
        )
except Exception as e:
    print(f"Warning: Could not register Gymnasium environments: {e}")

# Define exports
__all__ = [
    # Version
    '__version__',
    
    # Main environments
    'PathColav3d',  # Legacy (always available)
    'OceanNavigationEnv',  # New architecture
    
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



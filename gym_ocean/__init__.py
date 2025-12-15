"""
Gym-Ocean: 基于 Gymnasium 的水下航行器强化学习环境。

核心环境：
- PathFollowingEnv
- HoverEnv
- TrajectoryTrackingEnv
- DockingEnv
- AreaCoverageEnv
- DataCollectionEnv

仍保留 AUVEnv(task=...) 兼容工厂，便于旧代码平滑迁移。
"""

__version__ = "0.2.0"

# Import configuration
from .config import get_default_config
# Import environments
from .envs import (
    AUVEnv,
    BaseAUVEnv,
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
    AreaCoverageEnv,
    DataCollectionEnv,
    AutoThrustController,
    ThrustControlMode,
)

# Import core abstractions
try:
    from .vehicles.vehicle import Vehicle
    from .config import (
        WorldConfig,
        PathConfig,
        OceanConfig,
        ObstacleConfig,
        TerrainConfig,
    )
    from .config.world_config import get_world_preset, WORLD_PRESETS
    _CORE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Core components not fully available: {e}")
    _CORE_AVAILABLE = False

# Import vehicles and navigation
try:
    from .vehicles import Remus100, Remus100Config, TTAUV, TTAUVConfig
    from .envs.path_following.navigation import PathFollower, WaypointManager, Path3D
    from .envs.trajectory_tracking.navigation import TrajectoryTracker, Trajectory
    from .vehicles import RK45Integrator
    _VEHICLES_AVAILABLE = True
except ImportError:
    _VEHICLES_AVAILABLE = False
    Remus100 = None
    Remus100Config = None
    TTAUV = None
    TTAUVConfig = None

# Import config utilities
try:
    from .config import (
        load_config,
        list_configs,
        create_env_from_config,
    )
    _CONFIG_AVAILABLE = True
except ImportError:
    _CONFIG_AVAILABLE = False

# Register Gymnasium environments
try:
    from gymnasium.envs.registration import register

    # Define available primary task types
    PRIMARY_TASK_TYPES = [
        'path_following',
        'hover',
        'trajectory_tracking',
        'docking',
        'area_coverage',
        'data_collection',
    ]

    # Define world presets for registration
    WORLD_PRESET_NAMES = ['beginner', 'intermediate', 'advanced', 'expert']

    ENTRY_POINTS = {
        'path_following': 'gym_ocean.envs:PathFollowingEnv',
        'hover': 'gym_ocean.envs:HoverEnv',
        'trajectory_tracking': 'gym_ocean.envs:TrajectoryTrackingEnv',
        'docking': 'gym_ocean.envs:DockingEnv',
        'area_coverage': 'gym_ocean.envs:AreaCoverageEnv',
        'data_collection': 'gym_ocean.envs:DataCollectionEnv',
    }

    # Register task-based environments
    # Format: Ocean-{TaskName}-v0
    for task_type in PRIMARY_TASK_TYPES:
        task_name = ''.join(word.capitalize() for word in task_type.split('_'))
        register(
            id=f'Ocean-{task_name}-v0',
            entry_point=ENTRY_POINTS[task_type],
            kwargs={
            },
            max_episode_steps=2000,
        )

    # Register world preset environments
    # Format: Ocean-{WorldPreset}-v0
    for preset_name in WORLD_PRESET_NAMES:
        register(
            id=f'Ocean-{preset_name}-v0',
            entry_point=ENTRY_POINTS['path_following'],
            kwargs={
                'world_preset': preset_name,
            },
            max_episode_steps=2000,
        )

    # Register main environment with default settings
    register(
        id='AUV-v0',
        entry_point=ENTRY_POINTS['path_following'],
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
    'BaseAUVEnv',
    'PathFollowingEnv',
    'HoverEnv',
    'TrajectoryTrackingEnv',
    'DockingEnv',
    'AreaCoverageEnv',
    'DataCollectionEnv',

    # Configuration
    'get_default_config',

    # Safe RL wrapper (use this for Safe RL)
    'SafeRLWrapper',
    'wrap_safe_rl',
]

# Import Safe RL wrapper
try:
    from .envs.wrappers import SafeRLWrapper, wrap_safe_rl
except ImportError:
    pass

# Add core exports if available
if _CORE_AVAILABLE:
    __all__.extend([
        # Base classes
        'Vehicle',
        # World config
        'WorldConfig',
        'PathConfig',
        'OceanConfig',
        'ObstacleConfig',
        'TerrainConfig',
        'get_world_preset',
        'WORLD_PRESETS',
    ])

# Add vehicle exports if available
if _VEHICLES_AVAILABLE:
    __all__.extend([
        'Remus100',
        'Remus100Config',
        'TTAUV',
        'TTAUVConfig',
        'PathFollower',
        'WaypointManager',
        'Path3D',
        'TrajectoryTracker',
        'Trajectory',
        'RK45Integrator',
    ])

# Add config exports if available
if _CONFIG_AVAILABLE:
    __all__.extend([
        'load_config',
        'list_configs',
        'create_env_from_config',
    ])

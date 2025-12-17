"""
Gym-Ocean: 基于 Gymnasium 的水下航行器强化学习环境。

核心环境：
- PathFollowingEnv
- HoverEnv
- TrajectoryTrackingEnv
- DockingEnv
- DataCollectionEnv
- TerrainFollowingEnv

环境创建方式（推荐）：
1. Gymnasium 标准: gym.make('Ocean-PathFollowing-v0')
2. 直接实例化: PathFollowingEnv()
3. YAML 配置: Config.from_yaml('path_following/default')
"""

__version__ = "0.2.0"

# Import configuration
from .config import get_default_config
# Import environments
from .envs import (
    BaseAUVEnv,
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
    DataCollectionEnv,
    TerrainFollowingEnv,
    AutoThrustController,
    ThrustControlMode,
)

# Import core abstractions
try:
    from .vehicles.vehicle import Vehicle
    from .config import (
        EnvironsConfig,
        PathConfig,
        OceanConfig,
        ObstacleConfig,
        TerrainConfig,
    )
    from .config.environs_config import get_environs_preset, ENVIRONS_PRESETS
    _CORE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Core components not fully available: {e}")
    _CORE_AVAILABLE = False

# Import vehicles and navigation
try:
    from .vehicles import Remus100, Remus100Config, TTAUV, TTAUVConfig
    from .envs.components.navigation import PathFollower, WaypointManager, TrajectoryTracker, Trajectory
    Path3D = None  # Deprecated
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
        Config,
        load_config,
        compose_config,
        list_configs,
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
        'data_collection',
    ]

    ENTRY_POINTS = {
        'path_following': 'gym_ocean.envs:PathFollowingEnv',
        'hover': 'gym_ocean.envs:HoverEnv',
        'trajectory_tracking': 'gym_ocean.envs:TrajectoryTrackingEnv',
        'docking': 'gym_ocean.envs:DockingEnv',
        'data_collection': 'gym_ocean.envs:DataCollectionEnv',
        'terrain_following': 'gym_ocean.envs:TerrainFollowingEnv',
    }

    # Register task-based environments
    # Format: Ocean-{TaskName}-v0
    for task_type in PRIMARY_TASK_TYPES:
        task_name = ''.join(word.capitalize() for word in task_type.split('_'))
        register(
            id=f'Ocean-{task_name}-v0',
            entry_point=ENTRY_POINTS[task_type],
            kwargs={},
            max_episode_steps=4000,
        )
    
    # Also register TerrainFollowing (not in PRIMARY_TASK_TYPES)
    register(
        id='Ocean-TerrainFollowing-v0',
        entry_point=ENTRY_POINTS['terrain_following'],
        kwargs={},
        max_episode_steps=4000,
    )

except Exception as e:
    print(f"Warning: Could not register Gymnasium environments: {e}")

# Define exports
__all__ = [
    # Version
    '__version__',

    # Task environments (推荐直接导入使用)
    'BaseAUVEnv',
    'PathFollowingEnv',
    'HoverEnv',
    'TrajectoryTrackingEnv',
    'DockingEnv',
    'DataCollectionEnv',
    'TerrainFollowingEnv',

    # Configuration
    'Config',
    'get_default_config',

    # Safe RL wrapper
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
        # Environs config
        'EnvironsConfig',
        'PathConfig',
        'OceanConfig',
        'ObstacleConfig',
        'TerrainConfig',
        'get_environs_preset',
        'ENVIRONS_PRESETS',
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
        'compose_config',
        'list_configs',
    ])

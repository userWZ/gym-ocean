"""
Gym-Ocean: Gymnasium environment for underwater vehicle navigation

A modular, professional-quality reinforcement learning environment
for training autonomous underwater vehicles (AUVs) in 3D path following
and obstacle avoidance tasks.

Architecture:
- PrimaryTask: Defines objectives and termination conditions
- RewardComponent: Composable reward functions
- CostComponent: Safe RL constraints
- WorldConfig: Clean environment specification

Example usage:
    # Simple usage
    from gym_ocean import AUVEnv
    env = AUVEnv(task='path_following')

    # Custom rewards
    env = AUVEnv(
        task='path_following',
        rewards=['tracking', 'obstacle_avoidance', 'energy'],
        reward_weights={'tracking': 1.0, 'obstacle_avoidance': 2.0}
    )

    # Safe RL
    env = AUVEnv(
        task='hover',
        costs=['collision', 'velocity', 'attitude']
    )

    # From preset
    from gym_ocean import create_env_from_preset
    env = create_env_from_preset('curriculum/level_1')

    # Via Gymnasium
    import gymnasium as gym
    env = gym.make('Ocean-PathFollowing-v0')
"""

__version__ = "0.2.0"

# Import configuration
from .config import get_default_config

# Import main environment
from .envs.auv_env import AUVEnv

# Import core abstractions
try:
    from .core.base_env import BaseOceanEnv
    from .core.vehicle import Vehicle
    from .core.physics_engine import PhysicsEngine
    from .core.reward_component import (
        RewardComponent,
        RewardComposer,
        CostComponent,
        CostComposer,
    )
    from .core.world_config import (
        WorldConfig,
        PathConfig,
        OceanConfig,
        ObstacleConfig,
        TerrainConfig,
        get_world_preset,
        WORLD_PRESETS,
    )
    from .tasks import (
        PrimaryTask,
        TaskStatus,
        PathFollowingPrimaryTask,
        HoverPrimaryTask,
        TrajectoryTrackingPrimaryTask,
        DockingPrimaryTask,
        PRIMARY_TASKS,
        get_primary_task,
        register_task,
        list_tasks,
    )
    # WorldGenerator is internal, use WorldConfig.generate() instead
    _CORE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Core components not fully available: {e}")
    _CORE_AVAILABLE = False

# Import vehicles and navigation
try:
    from .vehicles import Remus100, Remus100Config
    from .navigation import PathFollower, WaypointManager, TrajectoryTracker, Trajectory
    from .simulation import (
        AnalyticalPhysicsEngine,
        EpisodeManager,
        RK45Integrator,
    )
    _VEHICLES_AVAILABLE = True
except ImportError:
    _VEHICLES_AVAILABLE = False
    Remus100 = None
    Remus100Config = None

# Import rewards and presets
try:
    from .rewards import (
        create_reward_composer,
        create_cost_composer,
        REWARD_COMPONENTS,
        COST_COMPONENTS,
    )
    from .presets import (
        load_preset,
        list_presets,
        save_preset,
        create_env_from_preset,
        get_preset_info,
    )
    _REWARDS_AVAILABLE = True
except ImportError:
    _REWARDS_AVAILABLE = False

# Register Gymnasium environments
try:
    from gymnasium.envs.registration import register

    # Define available primary task types
    PRIMARY_TASK_TYPES = ['path_following', 'hover', 'trajectory_tracking', 'docking']

    # Define world presets for registration
    WORLD_PRESET_NAMES = ['beginner', 'intermediate', 'advanced', 'expert']

    # Register task-based environments
    # Format: Ocean-{TaskName}-v0
    for task_type in PRIMARY_TASK_TYPES:
        task_name = ''.join(word.capitalize() for word in task_type.split('_'))
        register(
            id=f'Ocean-{task_name}-v0',
            entry_point='gym_ocean.envs:AUVEnv',
            kwargs={
                'task': task_type,
            },
            max_episode_steps=2000,
        )

    # Register world preset environments
    # Format: Ocean-{WorldPreset}-v0
    for preset_name in WORLD_PRESET_NAMES:
        register(
            id=f'Ocean-{preset_name}-v0',
            entry_point='gym_ocean.envs:AUVEnv',
            kwargs={
                'task': 'path_following',
                'world_preset': preset_name,
            },
            max_episode_steps=2000,
        )

    # Register main environment with default settings
    register(
        id='AUV-v0',
        entry_point='gym_ocean.envs:AUVEnv',
        kwargs={
            'task': 'path_following',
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
        'BaseOceanEnv',
        'Vehicle',
        'PhysicsEngine',
        # Reward system
        'RewardComponent',
        'RewardComposer',
        'CostComponent',
        'CostComposer',
        # World config
        'WorldConfig',
        'PathConfig',
        'OceanConfig',
        'ObstacleConfig',
        'TerrainConfig',
        'get_world_preset',
        'WORLD_PRESETS',
        # Primary tasks
        'PrimaryTask',
        'TaskStatus',
        'PathFollowingPrimaryTask',
        'HoverPrimaryTask',
        'TrajectoryTrackingPrimaryTask',
        'DockingPrimaryTask',
        'PRIMARY_TASKS',
        'get_primary_task',
        'register_task',
        'list_tasks',
    ])

# Add vehicle exports if available
if _VEHICLES_AVAILABLE:
    __all__.extend([
        'AUV',
        'AUVConfig',
        'PathFollower',
        'WaypointManager',
        'TrajectoryTracker',
        'Trajectory',
        'AnalyticalPhysicsEngine',
        'EpisodeManager',
        'RK45Integrator',
    ])

# Add reward/preset exports if available
if _REWARDS_AVAILABLE:
    __all__.extend([
        'create_reward_composer',
        'create_cost_composer',
        'REWARD_COMPONENTS',
        'COST_COMPONENTS',
        'load_preset',
        'list_presets',
        'save_preset',
        'create_env_from_preset',
        'get_preset_info',
    ])

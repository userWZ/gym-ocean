"""
gym-ocean 环境的配置系统。

支持类似 Hydra 的配置组合：
    defaults.yaml → {task}/default.yaml → preset.yaml → 运行时覆盖

推荐用法：
    import gym_ocean

    env = gym_ocean.make('path_following/curriculum/beginner')

    # 或者手动加载
    from gym_ocean.config import Config
    from gym_ocean.envs import PathFollowingEnv

    config = Config.from_yaml('path_following/curriculum/beginner')
    env = PathFollowingEnv(env_config=config)
"""

from ._core.config import Config
from ._core.safety_config import (
    SafetyConfig,
    TerrainClearanceSafetyConfig,
    VelocitySafetyConfig,
    AttitudeSafetyConfig,
    EnergySafetyConfig,
)
from ._core.sensor import (
    FLSConfig,
    DVLConfig,
    USBLConfig,
)

from ._core.environs_config import (
    EnvironsConfig,
    CurrentConfig,
    TerrainConfig,
    BoundsConfig,
    get_environs_preset,
    ENVIRONS_PRESETS,
)

from ._core.task_config import (
    BaseTaskConfig,
    PathConfig,
    ObstacleConfig,
    PathFollowingTaskConfig,
    HoverTaskConfig,
    DockingTaskConfig,
    TrajectoryTrackingTaskConfig,
    DataCollectionTaskConfig,
    TerrainFollowingTaskConfig,
    TidalNavTaskConfig,
    WaypointNavTaskConfig,
    DepthTrackingTaskConfig,
    TargetTrackingTaskConfig,
    TASK_CONFIG_REGISTRY,
    resolve_task_config,
)

from ._core.loader import (
    CONFIG_DIR,
    TASKS,
    compose_config,
    load_config,
    get_default_config,
    list_configs,
    list_tasks,
    _deep_merge,
)

__all__ = [
    'CONFIG_DIR',
    'TASKS',
    'Config',
    'SafetyConfig',
    'TerrainClearanceSafetyConfig',
    'VelocitySafetyConfig',
    'AttitudeSafetyConfig',
    'EnergySafetyConfig',
    'FLSConfig',
    'DVLConfig',
    'USBLConfig',
    'EnvironsConfig',
    'CurrentConfig',
    'TerrainConfig',
    'BoundsConfig',
    'get_environs_preset',
    'ENVIRONS_PRESETS',
    'BaseTaskConfig',
    'PathConfig',
    'ObstacleConfig',
    'PathFollowingTaskConfig',
    'HoverTaskConfig',
    'DockingTaskConfig',
    'TrajectoryTrackingTaskConfig',
    'DataCollectionTaskConfig',
    'TerrainFollowingTaskConfig',
    'TidalNavTaskConfig',
    'TASK_CONFIG_REGISTRY',
    'resolve_task_config',
    'compose_config',
    'load_config',
    'list_configs',
    'list_tasks',
    'WaypointNavTaskConfig',
    'DepthTrackingTaskConfig',
    'TargetTrackingTaskConfig',
]

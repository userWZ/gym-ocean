"""
Gym-Ocean: 基于 Gymnasium 的水下航行器强化学习环境。

核心环境：
- PathFollowingEnv
- HoverEnv
- TrajectoryTrackingEnv
- DockingEnv
- DataCollectionEnv
- TerrainFollowingEnv
- TerrainFollowingV2Env
- TargetTrackingEnv

环境创建方式（推荐）：
1. 统一工厂函数: gym_ocean.make('path_following/curriculum/beginner')
2. Gymnasium 标准: gym.make('Ocean-PathFollowing-v0')
3. 直接实例化: PathFollowingEnv(env_config=config)

示例:
    import gym_ocean
    
    # 从 YAML 配置创建环境（推荐）
    env = gym_ocean.make('path_following/curriculum/beginner')
    env = gym_ocean.make('hover/default', render_mode='human')
    
    # 带配置覆盖
    env = gym_ocean.make('path_following/default', max_steps=1000)
"""

__version__ = "0.4.0"

# Gymnasium environment plugin entrypoint.
# 由于本包在模块导入时已完成环境注册，这里保持为 no-op，
# 仅用于满足 gymnasium 对 entrypoint 形态（module:function）的要求。
def register_gym_ocean_envs() -> None:
    """Gymnasium envs 插件入口函数（用于触发环境注册）。"""
    return None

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
    TerrainFollowingV2Env,
    TidalNavEnv,
    WaypointNavEnv,
    DepthTrackingEnv,
    TargetTrackingEnv,
    AutoThrustController,
    ThrustControlMode,
)

# Import core abstractions
try:
    from .vehicles.vehicle import Vehicle
    from .config import (
        EnvironsConfig,
        PathConfig,
        CurrentConfig,
        ObstacleConfig,
        TerrainConfig,
    )
    from .config import get_environs_preset, ENVIRONS_PRESETS
    _CORE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Core components not fully available: {e}")
    _CORE_AVAILABLE = False

# Import vehicles and navigation
try:
    from .vehicles import (
        Remus100,
        Remus100Config,
        TTAUV,
        TTAUVConfig,
        BlueROV2Heavy,
        BlueROV2HeavyConfig,
    )
    from .envs.components.navigation import PathFollower, TrajectoryTracker
    from .envs.components.generation import Trajectory
    from .vehicles import RK45Integrator
    _VEHICLES_AVAILABLE = True
except ImportError:
    _VEHICLES_AVAILABLE = False
    Remus100 = None
    Remus100Config = None
    TTAUV = None
    TTAUVConfig = None
    BlueROV2Heavy = None
    BlueROV2HeavyConfig = None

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
    ENTRY_POINTS = {
        'path_following': 'gym_ocean.envs:PathFollowingEnv',
        'hover': 'gym_ocean.envs:HoverEnv',
        'trajectory_tracking': 'gym_ocean.envs:TrajectoryTrackingEnv',
        'docking': 'gym_ocean.envs:DockingEnv',
        'data_collection': 'gym_ocean.envs:DataCollectionEnv',
        'terrain_following': 'gym_ocean.envs:TerrainFollowingEnv',
        'tidal_nav': 'gym_ocean.envs:TidalNavEnv',
        'waypoint_nav': 'gym_ocean.envs:WaypointNavEnv',
        'depth_tracking': 'gym_ocean.envs:DepthTrackingEnv',
        'target_tracking': 'gym_ocean.envs:TargetTrackingEnv',
    }

    for task_type, entry_point in ENTRY_POINTS.items():
        task_name = ''.join(word.capitalize() for word in task_type.split('_'))
        register(
            id=f'Ocean-{task_name}-v0',
            entry_point=entry_point,
            kwargs={},
            max_episode_steps=4000,
        )

    register(
        id='Ocean-TerrainFollowing-v2',
        entry_point='gym_ocean.envs:TerrainFollowingV2Env',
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
    'TerrainFollowingV2Env',
    'TidalNavEnv',
    'WaypointNavEnv',
    'DepthTrackingEnv',
    'TargetTrackingEnv',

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
        'CurrentConfig',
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
        'BlueROV2Heavy',
        'BlueROV2HeavyConfig',
        'PathFollower',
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


# ==============================================================================
# 统一的环境创建工厂函数
# ==============================================================================

# 任务名到环境类的映射
_TASK_ENV_MAP = {
    'path_following': PathFollowingEnv,
    'hover': HoverEnv,
    'trajectory_tracking': TrajectoryTrackingEnv,
    'docking': DockingEnv,
    'data_collection': DataCollectionEnv,
    'terrain_following': TerrainFollowingEnv,
    'terrain_following_v2': TerrainFollowingV2Env,
    'tidal_nav': TidalNavEnv,
    'waypoint_nav': WaypointNavEnv,
    'depth_tracking': DepthTrackingEnv,
    'target_tracking': TargetTrackingEnv,
}


def make(config_or_name, render_mode=None, **overrides):
    """
    统一的环境创建工厂函数。
    
    这是创建 gym-ocean 环境的推荐方式，会根据配置自动选择正确的环境类。
    
    Args:
        config_or_name: 配置名称字符串（如 'path_following/curriculum/beginner'）
                        或 Config 对象
        render_mode: 渲染模式 ('human', 'rgb_array', None)
        **overrides: 配置覆盖参数
    
    Returns:
        对应任务的环境实例
    
    Examples:
        >>> import gym_ocean
        
        # 从 YAML 配置创建（推荐）
        >>> env = gym_ocean.make('path_following/curriculum/beginner')
        >>> env = gym_ocean.make('hover/default', render_mode='human')
        
        # 带配置覆盖
        >>> env = gym_ocean.make('path_following/default', max_steps=1000)
        
        # 从 Config 对象创建
        >>> from gym_ocean.config import Config
        >>> config = Config.from_yaml('path_following/default')
        >>> env = gym_ocean.make(config)
    
    Raises:
        ValueError: 当任务类型未知时
        FileNotFoundError: 当配置文件不存在时
    """
    # 处理输入：字符串或 Config 对象
    if isinstance(config_or_name, str):
        config = Config.from_yaml(config_or_name, **overrides)
        config_name = config_or_name
    elif hasattr(config_or_name, 'task'):
        # Config 对象
        config = config_or_name
        if overrides:
            config = config.merge(overrides)
        config_name = None
    else:
        raise TypeError(
            f"config_or_name 必须是字符串或 Config 对象，"
            f"收到 {type(config_or_name)}"
        )
    
    # 确定任务类型
    task = config.task
    if task is None and config_name:
        # 从配置路径推断：'path_following/curriculum/beginner' -> 'path_following'
        task = config_name.split('/')[0]
    
    if task is None:
        task = 'path_following'  # 默认任务
    
    # 获取环境类
    if task not in _TASK_ENV_MAP:
        available = list(_TASK_ENV_MAP.keys())
        raise ValueError(
            f"未知的任务类型: '{task}'。"
            f"可用任务: {available}"
        )
    
    env_class = _TASK_ENV_MAP[task]
    
    # 创建并返回环境
    return env_class(env_config=config, render_mode=render_mode)


# 添加到导出列表
__all__.append('make')

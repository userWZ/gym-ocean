"""
地形跟踪传统控制方法。

提供 LOS-PID 和 SMC 控制器作为 Safe RL 的基线对比方法。

控制器:
- LOSPIDController: LOS 导引 + PID 控制
- TerrainFollowingSMC: 滑模控制

使用示例:
    >>> from algorithms.baseline.classical.terrain_following import (
    ...     LOSPIDController,
    ...     TerrainFollowingSMC,
    ...     create_los_pid_controller,
    ...     create_terrain_following_smc,
    ... )
    >>> 
    >>> # LOS-PID
    >>> controller = create_los_pid_controller({
    ...     'target_clearance': 10.0,
    ...     'lookahead_distance': 15.0,
    ... })
    >>> 
    >>> # SMC
    >>> smc = create_terrain_following_smc({
    ...     'target_clearance': 10.0,
    ...     'use_adaptive': True,
    ... })
"""

from .los_pid import (
    LOSPIDController,
    LOSGuidance,
    AltitudeController,
    PIDController,
    PIDGains,
    create_los_pid_controller,
)

from .smc import (
    TerrainFollowingSMC,
    SMCController,
    AdaptiveSMC,
    IntegralSMC,
    SMCParams,
    create_terrain_following_smc,
)

__all__ = [
    # LOS-PID
    'LOSPIDController',
    'LOSGuidance',
    'AltitudeController',
    'PIDController',
    'PIDGains',
    'create_los_pid_controller',
    
    # SMC
    'TerrainFollowingSMC',
    'SMCController',
    'AdaptiveSMC',
    'IntegralSMC',
    'SMCParams',
    'create_terrain_following_smc',
]

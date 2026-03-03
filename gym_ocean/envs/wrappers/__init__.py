"""
Environment wrappers for gym_ocean

Available wrappers:
- SafeRLWrapper: Adds cost computation for Safe RL algorithms
- SafeVecEnv: Vectorized environment for parallel Safe RL training
- PINNObservationWrapper: Adds PINN flow features to observation
- OmniSafeWrapper: Converts gym_ocean envs to OmniSafe CMDP format
- ResidualRLWrapper: Combines classical controller with RL residual
- AdaptiveResidualRLWrapper: Learned gating between baseline and RL
"""

from .safe_rl_wrapper import SafeRLWrapper, wrap_safe_rl
from .safe_vec_env import (
    SafeVecEnv,
    SubprocSafeVecEnv,
    DummySafeVecEnv,
    make_safe_vec_env,
)
from .pinn_wrapper import PINNObservationWrapper
from .omnisafe_wrapper import (
    OmniSafeWrapper,
    GymOceanCMDP,
    wrap_for_omnisafe,
    register_gym_ocean_envs,
    HAS_OMNISAFE,
)
from .residual import (
    ResidualRLWrapper,
    AdaptiveResidualRLWrapper,
    wrap_residual_rl,
    BaselineController,
    PIDBaselineController,
    LOSPIDBaselineController,
    HoverPIDBaselineController,
    HoverLQRBaselineController,
    TrajectoryTrackingBaselineController,
    DockingPIDBaselineController,
    create_baseline_controller,
    GatingNetwork,
    AdaptiveResidualExtractor,
)

__all__ = [
    # Single environment wrapper
    'SafeRLWrapper',
    'wrap_safe_rl',
    # Vectorized environments
    'SafeVecEnv',
    'SubprocSafeVecEnv',
    'DummySafeVecEnv',
    'make_safe_vec_env',
    # PINN wrapper
    'PINNObservationWrapper',
    # OmniSafe integration
    'OmniSafeWrapper',
    'GymOceanCMDP',
    'wrap_for_omnisafe',
    'register_gym_ocean_envs',
    'HAS_OMNISAFE',
    # Residual RL
    'ResidualRLWrapper',
    'AdaptiveResidualRLWrapper',
    'wrap_residual_rl',
    'BaselineController',
    'PIDBaselineController',
    'LOSPIDBaselineController',
    'HoverPIDBaselineController',
    'HoverLQRBaselineController',
    'TrajectoryTrackingBaselineController',
    'DockingPIDBaselineController',
    'create_baseline_controller',
    'GatingNetwork',
    'AdaptiveResidualExtractor',
]

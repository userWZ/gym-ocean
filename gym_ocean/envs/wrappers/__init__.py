"""
Environment wrappers for gym_ocean

Available wrappers:
- SafeRLWrapper: Adds cost computation for Safe RL algorithms
- SafeVecEnv: Vectorized environment for parallel Safe RL training
- PINNObservationWrapper: Adds PINN flow features to observation
- OmniSafeWrapper: Converts gym_ocean envs to OmniSafe CMDP format
"""

from .safe_rl_wrapper import SafeRLWrapper, wrap_safe_rl
from .safe_vec_env import (
    SafeVecEnv,
    SubprocSafeVecEnv,
    DummySafeVecEnv,
    make_safe_vec_env,
)
from .pinn_wrapper import PINNObservationWrapper

# OmniSafe integration (optional dependency)
try:
    from .omnisafe_wrapper import (
        OmniSafeWrapper,
        GymOceanCMDP,
        wrap_for_omnisafe,
        register_gym_ocean_envs,
    )
    _HAS_OMNISAFE = True
except (ImportError, ModuleNotFoundError):
    _HAS_OMNISAFE = False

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
]

if _HAS_OMNISAFE:
    __all__ += [
        'OmniSafeWrapper',
        'GymOceanCMDP',
        'wrap_for_omnisafe',
        'register_gym_ocean_envs',
    ]


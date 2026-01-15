"""
Environment wrappers for gym_ocean

Available wrappers:
- SafeRLWrapper: Adds cost computation for Safe RL algorithms
- SafeVecEnv: Vectorized environment for parallel Safe RL training
- PINNObservationWrapper: Adds PINN flow features to observation
"""

from .safe_rl_wrapper import SafeRLWrapper, wrap_safe_rl
from .safe_vec_env import (
    SafeVecEnv,
    SubprocSafeVecEnv,
    DummySafeVecEnv,
    make_safe_vec_env,
)
from .pinn_wrapper import PINNObservationWrapper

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


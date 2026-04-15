"""
Environment wrappers for gym_ocean

Available wrappers:
- SafeRLWrapper: Adds cost computation for Safe RL algorithms
- SafeVecEnv: Vectorized environment for parallel Safe RL training
- OmniSafeWrapper: Converts gym_ocean envs to OmniSafe CMDP format
- ResidualRLWrapper: Combines classical controller with RL residual
- AdaptiveResidualRLWrapper: Learned gating between baseline and RL
"""

from typing import Any

from .safe_rl_wrapper import SafeRLWrapper, wrap_safe_rl
from .safe_vec_env import (
    SafeVecEnv,
    SubprocSafeVecEnv,
    DummySafeVecEnv,
    make_safe_vec_env,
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


def _raise_omnisafe_import_error(*args: Any, **kwargs: Any) -> Any:
    """在缺少 omnisafe 依赖时提供清晰报错。"""
    raise ModuleNotFoundError(
        "未安装可选依赖 'omnisafe'。如需使用 OmniSafe 集成，请先安装 omnisafe。"
    )


try:
    from .omnisafe_wrapper import (
        OmniSafeWrapper,
        GymOceanCMDP,
        wrap_for_omnisafe,
        register_gym_ocean_envs,
    )
except ModuleNotFoundError as exc:
    if exc.name != 'omnisafe':
        raise

    class OmniSafeWrapper:  # type: ignore[no-redef]
        """缺少 omnisafe 时的占位类。"""

        def __init__(self, *args: Any, **kwargs: Any):
            _raise_omnisafe_import_error(*args, **kwargs)

    class GymOceanCMDP:  # type: ignore[no-redef]
        """缺少 omnisafe 时的占位类。"""

        def __init__(self, *args: Any, **kwargs: Any):
            _raise_omnisafe_import_error(*args, **kwargs)

    wrap_for_omnisafe = _raise_omnisafe_import_error
    register_gym_ocean_envs = _raise_omnisafe_import_error

__all__ = [
    # Single environment wrapper
    'SafeRLWrapper',
    'wrap_safe_rl',
    # Vectorized environments
    'SafeVecEnv',
    'SubprocSafeVecEnv',
    'DummySafeVecEnv',
    'make_safe_vec_env',
    # OmniSafe integration
    'OmniSafeWrapper',
    'GymOceanCMDP',
    'wrap_for_omnisafe',
    'register_gym_ocean_envs',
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

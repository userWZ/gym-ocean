"""
Safe Reinforcement Learning for AUV Navigation.

支持两种后端：
1. LagrangianPPO (基于 SB3): safe_rl/algorithms/lagrangian_ppo.py
2. OmniSafe (可选): 需要 pip install omnisafe

OmniSafe 环境包装器位于 gym_ocean.envs.wrappers:
- OmniSafeWrapper: Gymnasium Wrapper，添加 cost 返回
- GymOceanCMDP: OmniSafe CMDP 注册环境
"""

# OmniSafe integration (optional)
try:
    from gym_ocean.envs.wrappers import (
        OmniSafeWrapper,
        GymOceanCMDP,
        wrap_for_omnisafe,
    )
    _HAS_OMNISAFE = True
except (ImportError, ModuleNotFoundError):
    _HAS_OMNISAFE = False

__all__ = []
if _HAS_OMNISAFE:
    __all__ += ['OmniSafeWrapper', 'GymOceanCMDP', 'wrap_for_omnisafe']


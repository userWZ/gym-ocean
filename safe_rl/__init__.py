"""
Safe Reinforcement Learning for AUV Navigation.

使用 OmniSafe (JMLR 2024) 进行 Safe RL 实验：
- train_omnisafe.py: OmniSafe 训练脚本（支持 30+ 算法）
- test_omnisafe.py: OmniSafe 集成测试
- run_safe_experiments.sh: 实验运行脚本

OmniSafe 环境包装器位于 gym_ocean.envs.wrappers:
- OmniSafeWrapper: Gymnasium Wrapper，添加 cost 返回
- GymOceanCMDP: OmniSafe CMDP 注册环境
"""

from gym_ocean.envs.wrappers import (
    OmniSafeWrapper,
    GymOceanCMDP,
    wrap_for_omnisafe,
)

__all__ = [
    'OmniSafeWrapper',
    'GymOceanCMDP',
    'wrap_for_omnisafe',
]


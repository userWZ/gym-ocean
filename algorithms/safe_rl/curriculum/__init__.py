"""
课程学习管理器。

包含：
- CACRLManager: 约束感知课程学习管理器
- CACRLStage: 课程阶段数据类
- DEFAULT_CACRL_STAGES: 预定义的课程配置
"""

from .cacrl_manager import (
    CACRLManager,
    CACRLStage,
    DEFAULT_CACRL_STAGES,
    StageEvaluation,
)

__all__ = [
    'CACRLManager',
    'CACRLStage',
    'DEFAULT_CACRL_STAGES',
    'StageEvaluation',
]

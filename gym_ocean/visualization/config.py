"""
可视化配置模块。

包含可视化系统的通用配置。
DataHistory 已迁移至 data_history.py，此处保留 re-export 以保持向后兼容。
"""

from typing import Dict, Tuple
from dataclasses import dataclass, field

from .utils import DEFAULT_COLORS

# 向后兼容：从 data_history 模块 re-export
from .data_history import DataHistory  # noqa: F401


@dataclass
class VisualizationConfig:
    """可视化配置。"""

    colors: Dict[str, str] = field(default_factory=lambda: DEFAULT_COLORS.copy())
    figsize: Tuple[int, int] = (14, 10)
    history_length: int = 10000

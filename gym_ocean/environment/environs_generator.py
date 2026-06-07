"""
Environs Generator — 根据 EnvironsConfig 创建环境对象。

职责：编排各子生成器的调用顺序，组装世界对象。
具体生成逻辑委托给：
- TerrainPreset: 地形生成
- CurrentPreset: 洋流生成

路径/轨迹/障碍物生成由任务层负责，不在此处理。
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..config import EnvironsConfig, BoundsConfig


@dataclass
class GeneratedWorld:
    """生成的环境对象容器。"""

    terrain: Any
    current: Any
    bounds: BoundsConfig


class EnvironsGenerator:
    """根据 EnvironsConfig 生成地形与洋流。"""

    def generate(
        self,
        environs_config: EnvironsConfig,
        terrain_rng: Optional[np.random.Generator] = None,
        current_rng: Optional[np.random.Generator] = None,
    ) -> GeneratedWorld:
        from .terrain import TerrainPreset
        from .current import CurrentPreset

        bounds = environs_config.bounds

        terrain = TerrainPreset.from_config(environs_config.terrain, bounds, rng=terrain_rng)
        current = CurrentPreset.from_config(
            environs_config.current,
            bounds,
            terrain,
            rng=current_rng,
        )

        return GeneratedWorld(
            terrain=terrain,
            current=current,
            bounds=bounds,
        )

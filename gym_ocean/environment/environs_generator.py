"""
Environs Generator 用于根据 EnvironsConfig 创建环境对象。

将 EnvironsConfig 规范转换为实际的环境对象 (terrain, currents, obstacles)。

职责：编排各子生成器的调用顺序，组装世界对象。
具体生成逻辑委托给：
- TerrainPresetGenerator: 地形生成  
- OceanGenerator: 洋流生成
- ObstacleGenerator: 障碍物生成

注意：路径/轨迹生成由任务层 (Task) 负责，不在此处理。
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    pass

from ..config import EnvironsConfig, BoundsConfig

@dataclass
class GeneratedWorld:
    """生成的环境对象容器。"""
    terrain: Any  # 地形对象
    current: Any  # OceanEnvironment 对象
    bounds: BoundsConfig  # 边界配置


class EnvironsGenerator:
    """
    根据 EnvironsConfig 生成环境对象（地形、洋流、障碍物）。

    职责：编排生成流程，组装世界对象。
    """

    def __init__(self, base_config: Optional[Dict[str, Any]] = None):
        """
        初始化生成器。

        Args:
            base_config: 基础环境配置 (用于默认值)
        """
        self.base_config = base_config or {}
        
        # 初始化子生成器
        from .obstacles import ObstacleGenerator
        from .ocean import OceanGenerator
        from .terrain import TerrainPresetGenerator
        
        self.obstacle_generator = ObstacleGenerator()
        self.ocean_generator = OceanGenerator()
        self.terrain_generator = TerrainPresetGenerator()

    def generate(self, environs_config: EnvironsConfig) -> GeneratedWorld:
        """
        根据配置生成世界对象。

        Args:
            environs_config: 世界配置

        Returns:
            GeneratedWorld: 包含地形、洋流、障碍物的容器
        """
        # 设置随机种子
        if environs_config.seed is not None:
            np.random.seed(environs_config.seed)

        # 从配置创建边界（简单直接）
        bounds = BoundsConfig.from_dict(environs_config.bounds)

        # 1. 生成地形 (包含静态岩石特征)
        terrain = self.terrain_generator.generate(environs_config.terrain, bounds)

        # 2. 生成洋流
        center_pos = np.array([
            (bounds.x_min + bounds.x_max) / 2,
            (bounds.y_min + bounds.y_max) / 2,
            (bounds.z_min + bounds.z_max) / 2,
        ])
        current = self.ocean_generator.generate(
            environs_config.ocean, 
            bounds, 
            terrain, 
            obstacles=[],
            initial_auv_pos=center_pos
        )

        return GeneratedWorld(
            terrain=terrain,
            current=current,
            bounds=bounds,
        )

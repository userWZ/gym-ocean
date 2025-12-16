"""
World Generator 用于根据 WorldConfig 创建环境对象。

将 WorldConfig 规范转换为实际的环境对象 (terrain, currents, obstacles)。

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

from ..config import WorldConfig, BoundsConfig

@dataclass
class GeneratedWorld:
    """生成的环境对象容器。"""
    terrain: Any  # 地形对象
    current: Any  # OceanEnvironment 对象
    bounds: BoundsConfig  # 边界配置


class WorldGenerator:
    """
    根据 WorldConfig 生成环境对象（地形、洋流、障碍物）。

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

    def generate(self, world_config: WorldConfig) -> GeneratedWorld:
        """
        根据配置生成世界对象。

        Args:
            world_config: 世界配置

        Returns:
            GeneratedWorld: 包含地形、洋流、障碍物的容器
        """
        # 设置随机种子
        if world_config.seed is not None:
            np.random.seed(world_config.seed)

        # 构建边界：严格使用配置中指定的，否则使用默认值
        # 注意：这里不再尝试从 Task 元素推断边界，实现 "Boundary-First" 原则
        bounds = BoundsConfig.from_config(self.base_config)
        
        if world_config.bounds is not None:
            if 'x' in world_config.bounds:
                bounds.x_min, bounds.x_max = world_config.bounds['x']
            if 'y' in world_config.bounds:
                bounds.y_min, bounds.y_max = world_config.bounds['y']
            if 'z' in world_config.bounds:
                bounds.z_min, bounds.z_max = world_config.bounds['z']
        
        # 必须确保边界已定义
        if bounds.x_min is None:
            bounds.x_min = -bounds.margin_x
            bounds.x_max = 100.0 + bounds.margin_x
            bounds.y_min = -50.0
            bounds.y_max = 50.0

        # 1. 生成地形 (包含静态岩石特征)
        # 岩石特征在 terrain_generator 内部处理 (若是 rocky 预设或配置了 rock_features)
        terrain = self.terrain_generator.generate(world_config.terrain, bounds)

        # 2. 生成洋流
        # 注意：不再传入 obstacles，因为动态障碍物现在属于 Task 层
        # 洋流生成不再依赖动态障碍物位置
        center_pos = np.array([
            (bounds.x_min + bounds.x_max) / 2,
            (bounds.y_min + bounds.y_max) / 2,
            -10.0
        ])
        current = self.ocean_generator.generate(
            world_config.ocean, 
            bounds, 
            terrain, 
            obstacles=[],  # World 层不生成动态障碍物
            initial_auv_pos=center_pos # 修正参数名
        )

        return GeneratedWorld(
            terrain=terrain,
            current=current,
            bounds=bounds,
        )

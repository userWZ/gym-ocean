"""
GEBCO 地形区域配置

为不同 AUV 任务定义适合的地形采样区间。
每个任务初始化时，可以从对应区间内随机选取一块地形。

基于台湾东北海域 GEBCO 数据分析得出。
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
from .terrain import Terrain

@dataclass
class TerrainRegion:
    """地形采样区域定义"""
    
    # 区域名称
    name: str
    
    # 中心坐标范围 (本地坐标，单位：米)
    # 初始化时从此范围内随机选取中心点
    x_range: Tuple[float, float]  # (min_x, max_x)
    y_range: Tuple[float, float]  # (min_y, max_y)
    
    # 提取的地形块大小
    size: float  # 正方形边长，单位：米
    
    # 期望的深度范围
    depth_range: Tuple[float, float]  # (min_depth, max_depth)，正值表示深度
    
    # 期望的地形变化量
    min_variation: float  # 最小深度变化，单位：米
    
    # 分辨率
    resolution: int = 100
    
    # 描述
    description: str = ""


# ============================================================================
# 台湾东北海域地形区域配置
# 基于 GEBCO 2025 数据分析
# 坐标系：本地 NED，原点在 (lon=121.5°, lat=24.5°)
# ============================================================================

# 最佳大陆坡位置（find_interesting_terrain.py 分析得出）
# 梯度 0.255 m/m，地形变化最丰富
BEST_SLOPE_CENTER = (39920, 33760)  # (39.92 km, 33.76 km)

# 大陆坡核心区域 - 以最佳位置为中心
CONTINENTAL_SLOPE_CORE = {
    'center': BEST_SLOPE_CENTER,
    'x_range': (37000, 43000),   # 最佳点 ± 3km
    'y_range': (31000, 37000),   
    'description': 'Continental slope core with max terrain variation (gradient ~0.25)'
}

# 大陆坡扩展区域
CONTINENTAL_SLOPE_EXTENDED = {
    'center': BEST_SLOPE_CENTER,
    'x_range': (35000, 45000),   # 最佳点 ± 5km
    'y_range': (28000, 40000),   
    'description': 'Extended continental slope region'
}


# ============================================================================
# 任务专用地形配置
# ============================================================================

TASK_TERRAIN_CONFIGS: Dict[str, TerrainRegion] = {
    
    # ========================================================================
    # 所有任务都以最佳大陆坡位置 (39.92km, 33.76km) 为中心
    # 该位置梯度 0.255 m/m，地形变化最丰富
    # ========================================================================
    
    # 悬停任务 - 小区域，最佳位置 ± 1.5km
    'hover': TerrainRegion(
        name='hover',
        x_range=(38400, 41400),   # 39.92 ± 1.5 km
        y_range=(32300, 35300),   # 33.76 ± 1.5 km
        size=200,
        depth_range=(20, 300),
        min_variation=25,
        resolution=80,
        description='Small region centered on best slope location'
    ),
    
    # 路径跟踪 - 中等区域，最佳位置 ± 2km
    'path_following': TerrainRegion(
        name='path_following',
        x_range=(37900, 41900),   # 39.92 ± 2 km
        y_range=(31800, 35800),   # 33.76 ± 2 km
        size=300,
        depth_range=(15, 350),
        min_variation=40,
        resolution=100,
        description='Medium region centered on best slope location'
    ),
    
    # 轨迹跟踪 - 较大区域，最佳位置 ± 3km
    'trajectory_tracking': TerrainRegion(
        name='trajectory_tracking',
        x_range=(36900, 42900),   # 39.92 ± 3 km
        y_range=(30800, 36800),   # 33.76 ± 3 km
        size=400,
        depth_range=(15, 400),
        min_variation=50,
        resolution=100,
        description='Larger region centered on best slope location'
    ),
    
    # 对接任务 - 小区域，最佳位置 ± 1.5km
    'docking': TerrainRegion(
        name='docking',
        x_range=(38400, 41400),
        y_range=(32300, 35300),
        size=150,
        depth_range=(30, 250),
        min_variation=15,
        resolution=60,
        description='Small region for docking centered on slope'
    ),
    
    # 数据采集 - 大区域，最佳位置 ± 4km
    'data_collection': TerrainRegion(
        name='data_collection',
        x_range=(35900, 43900),   # 39.92 ± 4 km
        y_range=(29800, 37800),   # 33.76 ± 4 km
        size=500,
        depth_range=(10, 500),
        min_variation=60,
        resolution=120,
        description='Large region centered on best slope location'
    ),
    
    # 避障导航 - 中大区域，最佳位置 ± 3.5km
    'obstacle_avoidance': TerrainRegion(
        name='obstacle_avoidance',
        x_range=(36400, 43400),   # 39.92 ± 3.5 km
        y_range=(30300, 37300),   # 33.76 ± 3.5 km
        size=500,
        depth_range=(15, 400),
        min_variation=70,
        resolution=120,
        description='Complex terrain centered on best slope'
    ),
}


class GEBCOTerrainSampler:
    """
    从 GEBCO 数据中为特定任务采样地形
    
    使用方法：
        sampler = GEBCOTerrainSampler('path/to/gebco.nc')
        terrain = sampler.sample_for_task('path_following')
    """
    
    def __init__(
        self,
        gebco_filepath: str,
        lon_bounds: Tuple[float, float] = (121.5, 123.0),
        lat_bounds: Tuple[float, float] = (24.5, 26.0)
    ):
        """
        初始化采样器
        
        Args:
            gebco_filepath: GEBCO NetCDF 文件路径
            lon_bounds: 经度范围
            lat_bounds: 纬度范围
        """
        from .gebco_manager import GEBCOManager
        
        self.gebco = GEBCOManager(
            filepath=gebco_filepath,
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
            resolution=200
        )
        self.configs = TASK_TERRAIN_CONFIGS.copy()
    
    def sample_for_task(
        self,
        task_name: str,
        seed: Optional[int] = None
    ) -> 'Terrain':
        """
        为指定任务采样地形
        
        Args:
            task_name: 任务名称 ('hover', 'path_following', etc.)
            seed: 随机种子（可选）
            
        Returns:
            Terrain 对象
        """
        if task_name not in self.configs:
            available = list(self.configs.keys())
            raise ValueError(f"Unknown task: {task_name}. Available: {available}")
        
        config = self.configs[task_name]
        return self.sample_from_region(config, seed)
    
    def sample_from_region(
        self,
        region: TerrainRegion,
        seed: Optional[int] = None,
        max_attempts: int = 10
    ) -> 'Terrain':
        """
        从指定区域采样地形
        
        Args:
            region: 区域配置
            seed: 随机种子
            max_attempts: 最大尝试次数
            
        Returns:
            满足条件的 Terrain 对象
        """
        if seed is not None:
            np.random.seed(seed)
        
        for attempt in range(max_attempts):
            # 在区间内随机选择中心点
            center_x = np.random.uniform(region.x_range[0], region.x_range[1])
            center_y = np.random.uniform(region.y_range[0], region.y_range[1])
            
            # 提取地形
            terrain = self.gebco.extract_subregion(
                center_x=center_x,
                center_y=center_y,
                size_x=region.size,
                size_y=region.size,
                resolution=region.resolution
            )
            
            # 检查是否满足条件
            z_min = terrain.terrain_data.min()
            z_max = terrain.terrain_data.max()
            variation = z_max - z_min
            
            # 检查深度范围（转换为正深度）
            depth_min = -z_max  # 最浅深度
            depth_max = -z_min  # 最深深度
            
            if (depth_min >= region.depth_range[0] and 
                depth_max <= region.depth_range[1] and
                variation >= region.min_variation):
                return terrain
        
        # 如果多次尝试失败，返回最后一个结果并发出警告
        import warnings
        warnings.warn(
            f"Could not find terrain meeting all criteria for {region.name} "
            f"after {max_attempts} attempts. Returning best effort result."
        )
        return terrain
    
    def get_region_info(self, task_name: str) -> Dict[str, Any]:
        """获取任务对应的区域信息"""
        if task_name not in self.configs:
            return {}
        
        config = self.configs[task_name]
        return {
            'name': config.name,
            'x_range_km': (config.x_range[0]/1000, config.x_range[1]/1000),
            'y_range_km': (config.y_range[0]/1000, config.y_range[1]/1000),
            'size_m': config.size,
            'depth_range_m': config.depth_range,
            'min_variation_m': config.min_variation,
            'description': config.description
        }
    
    def list_tasks(self) -> List[str]:
        """列出所有可用的任务"""
        return list(self.configs.keys())


def get_terrain_for_task(
    task_name: str,
    gebco_filepath: Optional[str] = None,
    seed: Optional[int] = None
) -> 'Terrain':
    """
    便捷函数：为指定任务获取地形
    
    Args:
        task_name: 任务名称
        gebco_filepath: GEBCO 文件路径（可选，默认使用内置路径）
        seed: 随机种子
        
    Returns:
        Terrain 对象
    """
    from pathlib import Path
    
    if gebco_filepath is None:
        # 尝试使用默认路径
        default_path = (
            Path(__file__).parent.parent.parent / 
            'visualization' / 'resources' / 'gebco' / 
            'gebco_2025_Taiwan_NE_Mixed.nc'
        )
        if default_path.exists():
            gebco_filepath = str(default_path)
        else:
            raise FileNotFoundError(
                f"No GEBCO file found at default path: {default_path}. "
                "Please provide gebco_filepath argument."
            )
    
    sampler = GEBCOTerrainSampler(gebco_filepath)
    return sampler.sample_for_task(task_name, seed)


def print_task_regions():
    """打印所有任务的地形区域配置"""
    print("\n" + "="*70)
    print("AUV 任务地形区域配置")
    print("="*70)
    
    for task_name, config in TASK_TERRAIN_CONFIGS.items():
        print(f"\n【{task_name}】")
        print(f"  区域范围: X=[{config.x_range[0]/1000:.1f}, {config.x_range[1]/1000:.1f}] km, "
              f"Y=[{config.y_range[0]/1000:.1f}, {config.y_range[1]/1000:.1f}] km")
        print(f"  地形块大小: {config.size}m × {config.size}m")
        print(f"  期望深度: {config.depth_range[0]}-{config.depth_range[1]}m")
        print(f"  最小变化: {config.min_variation}m")
        print(f"  分辨率: {config.resolution}")
        print(f"  说明: {config.description}")


if __name__ == '__main__':
    print_task_regions()

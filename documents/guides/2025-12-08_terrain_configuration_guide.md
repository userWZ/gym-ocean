# 地形配置指南

## 模块结构

```
gym_ocean/environment/terrain/
├── __init__.py           # 模块导出
├── seafloor.py           # Terrain 核心类
├── generator.py          # TerrainGenerator 构建器
├── presets.py            # TerrainPresets 预设地形
├── gebco_manager.py      # GEBCO 真实数据加载
└── gebco_regions.py      # 任务专用采样区域
```

## 地形初始化方式

### 方式 1：使用预设 (推荐用于训练)

```python
from gym_ocean.environment.terrain import TerrainPresets

# 可用预设
terrain = TerrainPresets.flat()              # 平坦
terrain = TerrainPresets.abyssal_plain()     # 深海平原
terrain = TerrainPresets.continental_slope() # 大陆坡
terrain = TerrainPresets.seamount_chain()    # 海山链
terrain = TerrainPresets.submarine_canyon()  # 海底峡谷
terrain = TerrainPresets.mid_ocean_ridge()   # 洋中脊
terrain = TerrainPresets.coastal_waters()    # 近岸浅水
terrain = TerrainPresets.complex()           # 复杂混合

# 自定义参数
terrain = TerrainPresets.complex(
    x_bounds=(-100, 100),
    y_bounds=(-100, 100),
    base_z=-80.0,
    resolution=100
)
```

### 方式 2：使用 TerrainGenerator 构建器

```python
from gym_ocean.environment.terrain import Terrain, TerrainGenerator

# 创建基础地形
base = Terrain.generate_flat(
    x_bounds=(-100, 100),
    y_bounds=(-100, 100),
    seafloor_z=-60.0,
    resolution=100
)

# 使用构建器添加特征
terrain = (
    TerrainGenerator(base)
    .add_seamount(center=(30, 30), height=25, radius=40, shape='plateau')
    .add_seamount(center=(-40, -20), height=18, radius=30, shape='cone')
    .add_canyon(start=(-80, -80), end=(80, 60), depth=20, width=25)
    .add_ridge(start=(-60, 50), end=(60, -50), height=15, width=20)
    .add_fractal(scale=5, octaves=4)
    .add_noise(amplitude=2.0)
    .build()
)
```

### 方式 3：从 GEBCO 真实数据加载

```python
from gym_ocean.environment.terrain import GEBCOManager

# 加载全区域
gebco = GEBCOManager(
    filepath='gebco_2025_Taiwan_NE_Mixed.nc',
    lon_bounds=(121.5, 123.0),
    lat_bounds=(24.5, 26.0)
)

# 提取适合 AUV 的小区域
terrain = gebco.extract_subregion(
    center_x=39920,  # 大陆坡最佳位置
    center_y=33760,
    size_x=300,      # 300m × 300m
    size_y=300,
    resolution=100
)
```

### 方式 4：按任务采样 GEBCO 地形

```python
from gym_ocean.environment.terrain import get_terrain_for_task, GEBCOTerrainSampler

# 便捷函数
terrain = get_terrain_for_task('path_following', seed=42)

# 或使用采样器
sampler = GEBCOTerrainSampler('gebco_2025_Taiwan_NE_Mixed.nc')
terrain = sampler.sample_for_task('hover', seed=123)
```

## 环境配置集成

### 通过 WorldConfig 配置

```python
from gym_ocean.envs.world import WorldConfig, TerrainConfig

# 使用预设名称
world = WorldConfig.create(
    path='random_3d',
    ocean='calm',
    terrain='complex'  # 'flat', 'slope', 'seamount', 'canyon', 'ridge', 'coastal', 'abyssal', 'complex'
)

# 详细配置
world = WorldConfig.create(
    path='random_3d',
    ocean='calm',
    terrain=TerrainConfig(
        preset='slope',
        seafloor_z=-80.0,
        shallow_z=-30.0,
        deep_z=-120.0,
        slope_direction='north',
        resolution=100,
        noise_amplitude=2.0
    )
)

# 从文件加载
world = WorldConfig.create(
    terrain=TerrainConfig(
        data_source='path/to/terrain.npy'
    )
)
```

### 在环境初始化时使用

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.world import WorldConfig

# 方式 A：使用 WorldConfig
env = PathFollowingEnv(
    world=WorldConfig.create(terrain='complex'),
    render_mode='human'
)

# 方式 B：使用预设
env = PathFollowingEnv(
    world_preset='advanced',  # 包含 terrain='slope'
    render_mode='human'
)
```

## 可用地形特征

### TerrainGenerator 支持的特征

| 方法 | 参数 | 说明 |
|-----|------|------|
| `add_seamount()` | center, height, radius, shape | 海山 (gaussian/cone/plateau) |
| `add_canyon()` | start, end, depth, width | 海底峡谷 |
| `add_ridge()` | start, end, height, width | 海脊 |
| `add_continental_shelf()` | position, transition_width, shallow_z, deep_z | 大陆架过渡 |
| `add_noise()` | amplitude, smoothness | 随机噪声 |
| `add_fractal()` | scale, octaves, persistence | 分形噪声 |

### Terrain 类方法

| 方法 | 参数 | 说明 |
|-----|------|------|
| `generate_flat()` | x_bounds, y_bounds, seafloor_z | 平坦海床 |
| `generate_slope()` | shallow_z, deep_z, direction | 斜坡海床 |
| `generate_with_features()` | features (list of dict) | 带特征的地形 |
| `from_file()` | filename | 从 .npy 文件加载 |
| `from_csv()` | filepath | 从 CSV 加载 |
| `from_netcdf()` | filepath | 从 NetCDF 加载 |
| `from_gebco()` | filepath, lon_bounds, lat_bounds | 从 GEBCO 加载 |

## 任务地形区域配置

定义在 `gebco_regions.py`:

```python
TASK_TERRAIN_CONFIGS = {
    'hover':              size=200m, 深度 20-300m
    'path_following':     size=300m, 深度 15-350m
    'trajectory_tracking': size=400m, 深度 15-400m
    'docking':            size=150m, 深度 30-250m
    'data_collection':    size=500m, 深度 10-500m
    'obstacle_avoidance': size=500m, 深度 15-400m
}
```

所有区域以大陆坡最佳位置 (39.92km, 33.76km) 为中心。

## 推荐使用场景

| 场景 | 推荐方式 | 代码示例 |
|-----|---------|---------|
| RL 训练 | TerrainPresets | `TerrainPresets.complex()` |
| 快速测试 | WorldConfig 预设 | `terrain='flat'` |
| 自定义特征 | TerrainGenerator | 构建器模式 |
| 真实坡度 | GEBCO 大区域 | `gebco.extract_subregion(size=1000)` |
| 任务采样 | GEBCOTerrainSampler | `get_terrain_for_task('hover')` |

## 注意事项

1. **GEBCO 分辨率限制**：~450m，百米级区域只有平滑坡度
2. **NED 坐标系**：z 为负表示水下，如 z=-50 表示 50m 深
3. **分辨率选择**：训练时 50-100 足够，可视化时 100-150

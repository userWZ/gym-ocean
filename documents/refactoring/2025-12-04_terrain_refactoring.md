# 海底地形模块重构文档

> 日期: 2025-12-04
> 版本: 2.0
> 状态: 完成

## 概述

本次重构统一了海底地形系统，解决了原有代码中的以下问题：
- 代码重复：`Terrain` 和 `SeafloorTerrain` 两个类功能重叠
- 坐标不一致：Terrain 使用正深度值，AUV 使用负 z 值
- 功能未集成：海山/峡谷生成功能存在但未被使用

重构后的系统采用统一的 **NED 坐标系**（North-East-Down），与 AUV 状态向量保持一致。

---

## 坐标系统说明

### NED 坐标系约定

| 坐标 | 含义 | 示例 |
|------|------|------|
| z = 0 | 水面 | 海平面 |
| z = -25 | 水下 25m | AUV 在 25m 深度 |
| z = -50 | 水下 50m | 海底位于 50m 深 |

### API 方法对照

| 旧方法 | 新方法 | 返回值 |
|--------|--------|--------|
| `get_depth_at_position(x, y)` | `get_water_depth(x, y)` | 正值深度 (如 50.0) |
| - | `get_seafloor_z(x, y)` | 负 z 坐标 (如 -50.0) |
| `get_clearance(x, y, z)` | `get_clearance(x, y, z)` | 距海底高度 (正值) |

---

## 模块结构

```
gym_ocean/environment/terrain/
├── __init__.py          # 导出 Terrain, TerrainGenerator, TerrainPresets
├── seafloor.py          # 核心 Terrain 类
├── generator.py         # TerrainGenerator 构建器
└── presets.py           # TerrainPresets 预设配置
```

---

## 核心 API 参考

### 1. Terrain 类

#### 创建地形

```python
from gym_ocean.environment.terrain import Terrain

# 方式 1: 生成平坦地形
terrain = Terrain.generate_flat(
    x_bounds=(-50, 150),      # X 范围
    y_bounds=(-50, 50),       # Y 范围
    seafloor_z=-50.0,         # 海底 z 坐标 (负值)
    resolution=100            # 网格分辨率
)

# 方式 2: 生成斜坡地形
terrain = Terrain.generate_slope(
    x_bounds=(-50, 150),
    y_bounds=(-50, 50),
    shallow_z=-20.0,          # 浅端 z 坐标
    deep_z=-80.0,             # 深端 z 坐标
    direction='north',        # 斜坡方向: 'north', 'south', 'east', 'west'
    resolution=100
)

# 方式 3: 从 GEBCO 数据加载
terrain = Terrain.from_gebco(
    filepath='path/to/GEBCO_2024.nc',
    lon_bounds=(120.0, 122.0),  # 经度范围
    lat_bounds=(30.0, 32.0),    # 纬度范围
    resolution=200
)
```

#### 查询方法

```python
# 获取海底 z 坐标 (负值)
seafloor_z = terrain.get_seafloor_z(x=50, y=0)  # 返回如 -50.0

# 获取水深 (正值)
depth = terrain.get_water_depth(x=50, y=0)  # 返回如 50.0

# 获取距海底高度
clearance = terrain.get_clearance(x=50, y=0, z=-25)  # 返回 25.0

# 检查是否在海底上方
is_safe = terrain.is_above_seafloor(x=50, y=0, z=-25, margin=5.0)  # True

# 获取安全深度范围
z_max, z_min = terrain.get_safe_depth_range(
    x=50, y=0,
    seafloor_margin=5.0,   # 距海底安全距离
    surface_margin=3.0     # 距海面安全距离
)
# z_max ≈ -3.0 (最浅), z_min ≈ -45.0 (最深)
```

#### 路径验证

```python
import numpy as np

waypoints = np.array([
    [0, 0, -20],
    [50, 0, -25],
    [100, 0, -20]
])

# 验证路径是否安全
is_valid, violations = terrain.is_path_valid(
    waypoints,
    seafloor_margin=5.0,
    surface_margin=3.0,
    n_samples=50  # 每段采样点数
)

if not is_valid:
    print(f"路径违规点: {violations}")

# 自动约束路径到安全范围
safe_waypoints = terrain.constrain_waypoints(
    waypoints,
    seafloor_margin=5.0,
    surface_margin=3.0
)
```

### 2. TerrainGenerator 构建器

使用 Builder 模式添加地质特征：

```python
from gym_ocean.environment.terrain import Terrain, TerrainGenerator

# 创建基础地形
base = Terrain.generate_flat(
    x_bounds=(-100, 100),
    y_bounds=(-100, 100),
    seafloor_z=-80.0,
    resolution=150
)

# 添加特征
terrain = (
    TerrainGenerator(base)
    # 添加海山
    .add_seamount(
        center=(0, 0),       # 中心位置
        height=30,           # 高度 (向上)
        radius=40,           # 半径
        shape='gaussian'     # 形状: 'gaussian', 'cone', 'plateau'
    )
    # 添加峡谷
    .add_canyon(
        start=(-80, -50),    # 起点
        end=(80, 50),        # 终点
        depth=20,            # 深度 (向下)
        width=25             # 宽度
    )
    # 添加海脊
    .add_ridge(
        start=(-80, 80),
        end=(80, -80),
        height=15,
        width=20
    )
    # 添加大陆架
    .add_continental_shelf(
        position=0,           # 过渡位置
        transition_width=40,  # 过渡宽度
        shallow_z=-20.0,
        deep_z=-100.0,
        direction='north'
    )
    # 添加自然噪声
    .add_noise(amplitude=2, smoothness=2)
    # 添加分形细节
    .add_fractal(scale=5, octaves=3, persistence=0.5)
    .build()
)
```

### 3. TerrainPresets 预设

快速创建常见地形：

```python
from gym_ocean.environment.terrain import TerrainPresets

# 平坦海底
terrain = TerrainPresets.flat(seafloor_z=-50.0)

# 深海平原 (带微弱起伏)
terrain = TerrainPresets.abyssal_plain(seafloor_z=-100.0)

# 大陆坡
terrain = TerrainPresets.continental_slope(
    shallow_z=-20.0,
    deep_z=-100.0
)

# 海山链
terrain = TerrainPresets.seamount_chain(base_z=-80.0)

# 海底峡谷系统
terrain = TerrainPresets.submarine_canyon(base_z=-60.0)

# 洋中脊 (带裂谷)
terrain = TerrainPresets.mid_ocean_ridge(base_z=-100.0)

# 近海浅水区
terrain = TerrainPresets.coastal_waters(
    shore_z=-5.0,
    offshore_z=-40.0
)

# 复杂地形 (混合特征)
terrain = TerrainPresets.complex(base_z=-50.0)
```

---

## GEBCO 数据获取与使用

### 什么是 GEBCO

GEBCO (General Bathymetric Chart of the Oceans) 是全球海洋水深数据集，提供高分辨率的海底地形数据。

### 获取 GEBCO 数据

#### 方式 1: 官方网站下载

1. 访问 [GEBCO 官网](https://www.gebco.net/data_and_products/gridded_bathymetry_data/)

2. 选择数据产品：
   - **GEBCO_2024** (推荐): 最新版本，15 弧秒分辨率 (~450m)
   - **GEBCO_2023**: 上一版本

3. 下载选项：
   - **全球数据**: ~7GB NetCDF 文件
   - **区域子集**: 使用在线工具选择特定区域

#### 方式 2: 使用 GEBCO 在线工具

1. 访问 [GEBCO Grid Download](https://download.gebco.net/)

2. 在地图上框选需要的区域

3. 选择格式：
   - **NetCDF** (推荐): `.nc` 格式，Python 直接读取
   - **GeoTIFF**: `.tif` 格式
   - **Esri ASCII**: `.asc` 格式

4. 下载生成的文件

#### 方式 3: 使用 ETOPO 数据

ETOPO 是 NOAA 提供的类似数据集：

1. 访问 [NOAA ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model)

2. 下载 ETOPO 2022 数据 (NetCDF 格式)

### GEBCO 数据结构

```
GEBCO_2024.nc
├── lat          # 纬度数组 (-90 到 90)
├── lon          # 经度数组 (-180 到 180)
└── elevation    # 高程数据 (负值为水下深度)
```

### 在 gym-ocean 中使用 GEBCO

#### 基本用法

```python
from gym_ocean.environment.terrain import Terrain

# 加载南海某区域
terrain = Terrain.from_gebco(
    filepath='/path/to/GEBCO_2024.nc',
    lon_bounds=(110.0, 115.0),  # 经度范围 (东经)
    lat_bounds=(15.0, 20.0),    # 纬度范围 (北纬)
    resolution=200              # 输出网格分辨率
)

# 查询某点深度
depth = terrain.get_water_depth(x=50, y=50)
print(f"水深: {depth:.1f}m")
```

#### 通过 WorldConfig 使用

```python
from gym_ocean.core.world_config import WorldConfig, TerrainConfig

world = WorldConfig.create(
    path='random_3d',
    ocean='moderate',
    terrain=TerrainConfig(
        preset='custom',
        data_source='/path/to/GEBCO_2024.nc',
        lon_bounds=(120.5, 121.5),
        lat_bounds=(31.0, 32.0),
        resolution=150
    )
)

# 生成环境
generated = world.generate()
terrain = generated.terrain
```

#### 完整示例：台湾海峡仿真

```python
from gym_ocean.environment.terrain import Terrain
from gym_ocean.core.world_config import WorldConfig, TerrainConfig, PathConfig

# 台湾海峡区域 GEBCO 数据
terrain_config = TerrainConfig(
    preset='custom',
    data_source='./data/GEBCO_2024_Taiwan_Strait.nc',
    lon_bounds=(119.0, 121.0),
    lat_bounds=(23.0, 25.0),
    resolution=200
)

# 创建世界配置
world = WorldConfig(
    path=PathConfig(
        type='random_3d',
        n_waypoints=8,
        depth_range=(-30, -10)
    ),
    terrain=terrain_config
)

# 生成并验证路径
generated = world.generate()

# 确保路径不会撞击海底
is_valid, violations = generated.terrain.is_path_valid(
    generated.path.waypoints,
    seafloor_margin=10.0,
    surface_margin=5.0
)

if not is_valid:
    print("警告: 路径存在碰撞风险，正在调整...")
    safe_waypoints = generated.terrain.constrain_waypoints(
        generated.path.waypoints,
        seafloor_margin=10.0,
        surface_margin=5.0
    )
```

### GEBCO 数据处理注意事项

1. **坐标转换**: GEBCO 使用经纬度，gym-ocean 使用局部笛卡尔坐标
   - `from_gebco()` 自动将经纬度转换为米制坐标
   - 原点设在选定区域的西南角

2. **数据大小**: 高分辨率全球数据很大
   - 建议下载感兴趣区域的子集
   - 使用合理的 resolution 参数

3. **深度符号**: GEBCO 的 elevation 字段
   - 负值 = 水下深度 (与 NED 一致)
   - 正值 = 陆地高度 (会被过滤)

4. **缺失数据**: 某些区域可能无数据
   - `from_gebco()` 会用默认深度填充

---

## WorldConfig 地形配置

### TerrainConfig 参数

```python
@dataclass
class TerrainConfig:
    # 预设类型
    preset: str = 'flat'
    # 可选: 'flat', 'slope', 'seamount', 'canyon',
    #       'ridge', 'coastal', 'abyssal', 'complex', 'custom'

    # 基础海底深度 (NED: 负值)
    seafloor_z: float = -50.0

    # 斜坡参数
    shallow_z: float = -20.0
    deep_z: float = -80.0
    slope_direction: str = 'north'

    # 程序化特征 (用于 preset='custom')
    features: Optional[List[Dict]] = None

    # GEBCO 数据源
    data_source: Optional[str] = None
    lon_bounds: Optional[Tuple[float, float]] = None
    lat_bounds: Optional[Tuple[float, float]] = None

    # 网格分辨率
    resolution: int = 100

    # 噪声幅度
    noise_amplitude: float = 2.0
```

### 使用示例

```python
from gym_ocean.core.world_config import WorldConfig

# 简单预设
world = WorldConfig.create(
    path='curved',
    ocean='moderate',
    terrain='seamount'  # 使用字符串预设
)

# 详细配置
world = WorldConfig.create(
    path='random_3d',
    ocean='rough',
    terrain={
        'preset': 'slope',
        'shallow_z': -15.0,
        'deep_z': -60.0,
        'slope_direction': 'east',
        'resolution': 150
    }
)
```

---

## 迁移指南

### 从旧 API 迁移

```python
# 旧代码
from gym_ocean.utils.seafloor_terrain import SeafloorTerrain
terrain = SeafloorTerrain(default_depth=50)
depth = terrain.get_depth_at_position(x, y)  # 返回正值

# 新代码
from gym_ocean.environment.terrain import Terrain
terrain = Terrain.generate_flat(seafloor_z=-50.0)
depth = terrain.get_water_depth(x, y)  # 返回正值 (兼容)
# 或者
z = terrain.get_seafloor_z(x, y)  # 返回负值 (推荐)
```

### 坐标系迁移

```python
# 旧: 深度为正值
old_depth = 50  # 表示 50m 深

# 新: NED 坐标，z 为负值
new_z = -50  # 表示 50m 深

# 转换
new_z = -abs(old_depth)
old_depth = abs(new_z)
```

---

## 删除的文件

| 文件 | 原因 |
|------|------|
| `gym_ocean/utils/seafloor_terrain.py` | 功能已合并到 `environment/terrain/` |

---

## 测试

运行地形模块测试：

```bash
# 使用 pytest
pytest tests/unit/test_ocean.py -v

# 或直接运行 Python 测试
python -c "
from gym_ocean.environment.terrain import Terrain, TerrainGenerator, TerrainPresets
import numpy as np

# 测试基本功能
terrain = Terrain.generate_flat(seafloor_z=-50.0)
assert terrain.get_seafloor_z(50, 50) < 0
assert terrain.get_water_depth(50, 50) > 0
print('All tests passed!')
"
```

---

## 相关文档

- [GEBCO 官方文档](https://www.gebco.net/data_and_products/gridded_bathymetry_data/)
- [NetCDF 格式说明](https://www.unidata.ucar.edu/software/netcdf/)
- [gym-ocean 架构文档](../architecture/)

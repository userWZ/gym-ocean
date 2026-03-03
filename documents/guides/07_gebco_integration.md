---
title: GEBCO 数据集成指南
version: 1.1.0
created: 2025-12-17
updated: 2026-03-04
author: Gym-Ocean Team
status: published
---

# GEBCO 数据集成指南

本指南说明如何在 gym-ocean 中使用真实的海底地形数据（GEBCO）。

## 快速开始

### 1. 安装依赖

```bash
pip install netCDF4 scipy
```

### 2. 下载 GEBCO 数据

#### 方法一：使用在线工具（推荐）
1. 访问：https://download.gebco.net/
2. 缩放到台湾东北部
3. 框选区域：
   - 西: 121.9°E
   - 东: 122.5°E
   - 南: 24.7°N
   - 北: 25.3°N
4. 选择格式：NetCDF (.nc)
5. 下载并保存为：`data/GEBCO_2024_Taiwan_NE.nc`

#### 方法二：使用设置脚本
```bash
python scripts/setup_gebco.py
```

### 3. 验证安装
```python
from gym_ocean.environment.terrain import GEBCOManager

# 加载数据
gebco = GEBCOManager(
    'data/GEBCO_2024_Taiwan_NE.nc',
    lon_bounds=(121.9, 122.5),
    lat_bounds=(24.7, 25.3),
    resolution=200
)

# 获取统计信息
stats = gebco.get_statistics()
print(f"海洋覆盖率: {stats['ocean_ratio']*100:.1f}%")
print(f"水深范围: {stats['depth_stats']['min_m']:.0f}-{stats['depth_stats']['max_m']:.0f}m")
```

## 使用方式

### 方式一：直接使用 GEBCOManager

```python
from gym_ocean.environment.terrain import GEBCOManager

# 创建管理器
gebco = GEBCOManager('gebco_data.nc', lon_bounds, lat_bounds)

# 查询深度
depth = gebco.get_depth_at_latlon(lat=25.0, lon=122.0)

# 检查碰撞
collision = gebco.check_collision(x=1000, y=1000, z=-50)
print(f"碰撞状态: {collision['type']}")

# 约束位置到安全范围
safe_pos = gebco.constrain_position(x, y, z, seafloor_margin=10)
```

### 方式二：使用 Terrain 类

```python
from gym_ocean.environment.terrain import Terrain

# 从 GEBCO 创建地形
terrain = Terrain.from_gebco(
    'data/GEBCO_2024_Taiwan_NE.nc',
    lon_bounds=(121.9, 122.5),
    lat_bounds=(24.7, 25.3),
    resolution=150
)

# 使用 Terrain API
seafloor_z = terrain.get_seafloor_z(x=1000, y=1000)  # 返回负值
water_depth = terrain.get_water_depth(x=1000, y=1000)  # 返回正值
```

### 方式三：使用配置文件

```python
from gym_ocean.config import Config, EnvironsConfig, TerrainConfig
from gym_ocean.envs import TerrainFollowingEnv

# 使用 GEBCO 数据源的地形配置
config = Config(
    task='terrain_following',
    env=EnvironsConfig.create(
        terrain=TerrainConfig(
            data_source='data/GEBCO_2024_Taiwan_NE.nc',
            lon_bounds=(121.9, 122.5),
            lat_bounds=(24.7, 25.3),
        ),
    ),
)

env = TerrainFollowingEnv(env_config=config)
obs, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

## 高级功能

### 1. 海陆掩膜处理

```python
# 加载包含陆地的数据
gebco = GEBCOManager(
    'data/gebco_with_land.nc',
    lon_bounds=(121.6, 122.3),  # 包含部分陆地
    lat_bounds=(24.7, 25.3),
    resolution=150
)

# 获取海陆统计
print(f"海洋占比: {gebco.ocean_ratio*100:.1f}%")
print(f"陆地占比: {gebco.land_ratio*100:.1f}%")

# 查找最近的海域点（如果在陆地上）
if gebco.terrain_z >= 0:
    ocean_point = gebco.find_nearest_ocean(x, y)
```

### 2. 路径验证与约束

```python
# 创建路径
waypoints = np.array([
    [2000, 2000, -50],
    [10000, 10000, -150],
    [18000, 18000, -100]
])

# 验证路径
is_valid, violations = terrain.is_path_valid(
    waypoints,
    seafloor_margin=15,
    surface_margin=5
)

if not is_valid:
    print("路径存在碰撞风险！")
    # 约束到安全路径
    safe_waypoints = terrain.constrain_waypoints(
        waypoints,
        seafloor_margin=15,
        surface_margin=5
    )
```

### 3. 预设场景

```python
from gym_ocean.environment.terrain.gebco_regions import get_terrain_for_task

# 为特定任务获取 GEBCO 地形
terrain = get_terrain_for_task('terrain_following', gebco_path='data/GEBCO_2024_Taiwan_NE.nc')
```

## 实用示例

### 示例 1：地形可视化

```python
import matplotlib.pyplot as plt
from gym_ocean.environment.terrain import GEBCOManager

gebco = GEBCOManager('data/GEBCO_2024_Taiwan_NE.nc', lon_bounds, lat_bounds)

# 绘制地形
plt.figure(figsize=(12, 8))
plt.imshow(gebco.terrain_data.T, cmap='ocean', origin='lower')
plt.colorbar(label='深度 (m)')
plt.title('台湾东北角海底地形')
plt.xlabel('X (网格点)')
plt.ylabel('Y (网格点)')
plt.show()
```

### 示例 2：碰撞检测

```python
# 在 AUV 仿真中每步检查
def auv_step_with_terrain(auv, terrain, action, dt=0.1):
    # 执行动作
    state = auv.step(action, dt)

    # 获取位置
    x, y, z = state[0:3]

    # 检查碰撞
    collision = terrain.check_collision(x, y, z, seafloor_margin=10)

    if collision['collision']:
        print(f"碰撞！类型: {collision['type']}")
        if collision['type'] == 'seafloor':
            print(f"距海底: {collision['clearance']:.1f}m")
        return state, False  # 终止

    return state, True  # 继续
```

### 示例 3：生成地形感知路径

```python
from gym_ocean.environment.terrain import Terrain
from gym_ocean.environment.terrain.generator import TerrainGenerator

# 使用真实地形作为基础
base_terrain = Terrain.from_gebco(
    'data/GEBCO_2024_Taiwan_NE.nc',
    lon_bounds=(121.9, 122.5),
    lat_bounds=(24.7, 25.3),
)

# 在真实地形上添加特征
terrain = (
    TerrainGenerator(base_terrain)
    .add_seamount(center=(15000, 15000), height=20, radius=500)
    .add_noise(amplitude=2)
    .build()
)
```

## 最佳实践

### 1. 安全余量建议

- **海底安全距离**: 10-20m（根据 AUV 大小调整）
- **海面安全距离**: 3-5m（避免露出水面）
- **陆地缓冲区**: 50-100m（如果包含陆地）

### 2. 性能优化

- 合理设置分辨率（100-200 通常足够）
- 预加载地形数据，避免每帧加载
- 使用插值缓存提高查询速度

### 3. 调试技巧

```python
# 可视化安全区域
def plot_safe_region(terrain):
    import numpy as np
    import matplotlib.pyplot as plt

    # 创建安全深度网格
    z_min, z_max = -50, -20  # AUV 工作深度范围

    # 检查每个点是否安全
    safe_mask = np.ones_like(terrain.terrain_data, dtype=bool)
    for i in range(terrain.terrain_data.shape[0]):
        for j in range(terrain.terrain_data.shape[1]):
            x = terrain.x_grid[i, j]
            y = terrain.y_grid[i, j]
            z = terrain.terrain_data[i, j]

            # 检查是否在安全范围内
            if z > z_max or z < z_min:
                safe_mask[i, j] = False

    # 绘制
    plt.figure()
    plt.imshow(safe_mask.T, cmap='RdYlGn', origin='lower')
    plt.title('安全区域（绿色=安全，红色=危险）')
    plt.show()
```

## 故障排除

### 常见问题

1. **"netCDF4 not found"**
   ```bash
   pip install netCDF4
   ```

2. **"File not found"**
   - 检查文件路径是否正确
   - 确保文件已下载到 `data/` 目录

3. **"Out of bounds"**
   - 检查经纬度范围是否正确
   - 确保查询位置在数据范围内

4. **"Memory error"**
   - 降低分辨率参数
   - 使用更小的区域范围

### 获取帮助

1. 运行诊断脚本：
   ```bash
   python scripts/setup_gebco.py
   ```

2. 查看示例：
   ```bash
   python examples/gebco_integration_example.py
   ```

3. 检查文档：
   - [地形模块文档](../documents/refactoring/2025-12-04_terrain_refactoring.md)
   - [API 参考](../gym_ocean/environment/terrain/)

## 数据来源

- **GEBCO 官网**: https://www.gebco.net/
- **下载工具**: https://download.gebco.net/
- **数据许可**: GEBCO 数据可在研究和教育目的下免费使用

---

更多信息请参考 [gym-ocean 文档](../docs/)。
# PyVista 3D 可视化系统

**日期**: 2025-12-08  
**状态**: 已实现

## 概述

为 gym-ocean 环境构建了基于 PyVista 的 3D 实时渲染系统，支持：

- 真实地形渲染（基于深度的颜色映射）
- 海面波浪效果（JONSWAP 波谱模型）
- 动态洋流可视化（2D 箭头风格）
- 涡旋漩涡效果（3D 螺旋线动画）
- AUV 模型和轨迹跟踪
- 相机跟随
- **多任务类型支持**

## 架构

### 核心组件

```
gym_ocean/utils/visualization/
├── __init__.py              # 导出接口
├── visualizer.py            # 原有 2D 渲染器 (matplotlib)
├── pyvista_renderer.py      # 新 3D 渲染器 (PyVista) ★
└── ocean_3d_viewer.py       # 静态 3D 查看器
```

### 类图

```
PyVistaRenderer
├── __init__(render_mode, window_size, off_screen, ...)
├── reset()                  # 重置渲染状态
├── update(env, action)      # 更新轨迹等状态
├── render(env) -> ndarray   # 渲染当前帧
├── close()                  # 关闭渲染器
│
├── _init_plotter(env)       # 初始化 PyVista plotter
├── _create_terrain_mesh()   # 创建地形网格
├── _create_wave_mesh()      # 创建波浪网格
├── _create_obstacles_mesh() # 创建障碍物网格
├── _create_auv_mesh()       # 创建 AUV 模型
├── _create_current_arrows() # 创建洋流箭头
└── _create_vortex_spiral()  # 创建涡旋螺旋
```

## 使用方法

### 1. 作为 `env.render()` 使用

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.world import WorldConfig

# 创建环境时指定渲染模式
env = PathFollowingEnv(
    world=WorldConfig.create(
        path='random_3d',
        ocean='moderate',
        terrain='complex'
    ),
    render_mode='pyvista'  # 使用 PyVista 3D 渲染
)

obs, info = env.reset(seed=42)

# 仿真循环
for step in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    env.render()  # 实时 3D 可视化
    
    if terminated or truncated:
        break

env.close()
```

### 2. 渲染模式

| 模式 | 说明 |
|-----|------|
| `'pyvista'` | 交互式 3D 窗口 |
| `'pyvista_human'` | 同上 |
| `'pyvista_rgb'` | 返回 RGB 图像数组（离屏渲染）|
| `'human'` | 原有 2D matplotlib 渲染 |
| `'rgb_array'` | 原有 2D RGB 数组 |

### 3. 独立脚本使用

```bash
# 静态场景截图
python examples/pyvista_env_demo.py

# 录制视频
python examples/pyvista_env_demo.py record

# 渲染特定步骤
python examples/pyvista_env_demo.py step 100

# 渲染跟踪最终结果
python examples/pyvista_env_demo.py final
```

## 支持的任务类型

渲染器会自动检测环境类型并添加相应的可视化元素：

| 任务 | 检测属性 | 可视化元素 |
|-----|---------|-----------|
| **PathFollowing** | `env.path.waypoints` | 绿色路径线 + 航点球体 |
| **Hover** | `env._target_position` | 靶心标记（同心环 + 十字 + 光柱） |
| **Docking** | `env._docking_position` | 对接站 + 进近通道 + 信标灯（可配置） |
| **DataCollection** | `env._sensor_nodes` | 传感器节点（贴合地面）+ 采集范围 + 缓冲指示灯 |
| **TrajectoryTracking** | `env.trajectory` | 紫色轨迹线 + 起点/终点标记 |

### Hover 任务

- **靶心标记**: 同心圆环 + 十字线 + 向上光柱
- **容差区域**: 半透明球体

### Docking 任务

对接站可通过配置文件自定义 (`config/docking/default.yaml`):

```yaml
docking_station:
  type: cylinder
  radius: 3.0
  height: 2.0
  dock_opening:
    radius: 1.5
    depth: 2.0
  approach_cone:
    length: 15.0
    angle: 30
    visible: true
  beacons:
    count: 4
    radius: 0.4
    color: yellow
  randomization:
    enabled: true
    position:
      x_range: [30, 100]
      y_range: [-50, 50]
      z_range: [-40, -15]
    direction:
      mode: random_horizontal  # fixed, random_horizontal, random_3d
```

### DataCollection 任务

传感器节点结构：
```
┌─●─┐  指示灯 (绿/黄/红 = 缓冲低/中/高)
│ │ │  天线
├───┤  主体
└───┘  底座（贴合海底）
═════  地面
```

- 使用 `terrain.get_seafloor_z()` 确保贴合地形
- 目标节点金色，普通节点青色

### 任务元素颜色

```python
# PathFollowing
path_color = '#32CD32'        # 酸橙绿
waypoint_color = '#228B22'    # 森林绿

# Hover
rings_color = '#FF4500'       # 橙红色同心环
cross_color = '#FF6600'       # 橙色十字
beam_color = '#FFA500'        # 光柱（半透明）

# Docking
dock_station = '#8B0000'      # 深红色
dock_opening = '#DC143C'      # 深红色
approach_cone = '#00FF00'     # 绿色（半透明）
beacons = '#FFFF00'           # 黄色

# DataCollection
sensor_target = '#FFD700'     # 金色（目标节点）
sensor_normal = '#00CED1'     # 青色（普通节点）
collection_zone = '#00FF00'   # 绿色（半透明）

# TrajectoryTracking
trajectory = '#9932CC'        # 暗兰紫
start_marker = '#00FF00'      # 绿色
end_marker = '#FF0000'        # 红色
```

## 可视化元素

### 地形

- 使用 `pv.StructuredGrid` 创建
- 颜色映射: `gist_earth`
- 支持下采样以提高性能

### 波浪

- 简化的 JONSWAP 波谱模型
- 多个波浪分量叠加
- 半透明效果 (opacity=0.3)

### 洋流

- 2D 线段 + 锥形箭头风格
- 双层显示 (-18m, -38m)
- 实时更新（每 5-10 帧）
- 透明度 50-60%

### 涡旋

- 3D 螺旋管道 (`pv.Spline` + `tube`)
- 从海面向下延伸
- 旋转动画（相位随时间变化）
- 颜色区分：
  - 青色 (#4ECDC4): 逆时针
  - 红色 (#FF6B6B): 顺时针

### AUV

- 简化鱼雷形状（圆柱 + 锥形头尾）
- 金色 (#FFD700)
- 支持姿态旋转

### 轨迹

- 橙色样条线 (#FF4500)
- 动态增长

## 性能优化

1. **地形下采样**: `subsample=2` 减少顶点数
2. **洋流更新频率**: 每 5-10 帧更新一次
3. **涡旋更新频率**: 每 3-5 帧更新一次
4. **轨迹点数限制**: 最多 500 点

## 文件列表

| 文件 | 说明 |
|-----|------|
| `gym_ocean/utils/visualization/pyvista_renderer.py` | 核心渲染器类 |
| `gym_ocean/envs/base_env.py` | 环境集成（75-91行） |
| `examples/pyvista_env_demo.py` | 完整演示脚本 |
| `examples/test_pyvista_render.py` | env.render() 测试 |
| `examples/demo_path_tracking.py` | 路径跟踪演示 |

## 依赖

```bash
pip install pyvista
```

## 输出示例

### 静态截图

- `demo_output/pyvista_env_demo.png` - 环境概览
- `demo_output/step_N.png` - 特定步骤
- `demo_output/tracking_final_result.png` - 跟踪结果

### 视频

- `demo_output/auv_motion.mp4` - AUV 运动视频

## 配置参数

```python
PyVistaRenderer(
    render_mode='human',      # 渲染模式
    window_size=(1280, 720),  # 窗口大小
    off_screen=False,         # 离屏渲染
    show_current=True,        # 显示洋流
    show_vortex=True,         # 显示涡旋
    show_trajectory=True,     # 显示轨迹
)
```

## Bug 修复记录

### 2025-12-08: 地形索引 Bug

**问题**: `get_seafloor_z()` 返回值与实际地形差异最大 ~10m，导致传感器穿透地面。

**根因**: `seafloor.py` 中 x/y 索引混淆：

```python
# 错误
x_grid, y_grid = self.terrain_data.shape  # shape=(ny, nx) 但赋值反了
return self.terrain_data[x_idx, y_idx]    # 索引顺序错误

# 修复
ny, nx = self.terrain_data.shape          # 正确：shape=(rows=ny, cols=nx)
return self.terrain_data[row_idx, col_idx] # row=y, col=x
```

**修复文件**: `gym_ocean/environment/terrain/seafloor.py`

### 2025-12-08: DataCollectionEnv 边界 Bug

**问题**: DataCollectionEnv 使用固定边界 `[0, 200]`，与地形边界不匹配。

**修复**: 在 `_task_reset()` 中使用地形边界初始化。

**修复文件**: `gym_ocean/envs/data_collection/env.py`

## 未来扩展

- [ ] 支持多 AUV 渲染
- [ ] 添加声纳可视化
- [ ] 支持 VR/AR 输出
- [ ] GPU 加速渲染
- [ ] 支持动态波浪

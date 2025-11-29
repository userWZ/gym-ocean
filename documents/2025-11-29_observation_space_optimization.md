# Observation Space Optimization

**Date**: 2025-11-29

## Summary

本次更新优化了观测空间设计，增加了灵活的配置选项，支持不同的训练场景和sim-to-real迁移需求。

## Changes

### 1. 新增 `observe_current` 参数

**目的**: 控制是否在观测中包含海流速度信息

**背景**:
- 真实AUV无法直接测量海流速度，通常需要通过DVL+IMU间接估计
- 直接观测海流会导致sim-to-real gap
- 提供开关选项，让用户根据场景选择

**修改文件**:
- `gym_ocean/config.py`: 添加 `'observe_current': True` 配置项
- `gym_ocean/envs/components/observation_manager.py`: 根据配置动态调整观测维度

**使用方式**:
```python
config = get_default_config()
config['observe_current'] = False  # 关闭海流观测 (用于sim-to-real)
env = AUVEnv(config=config)
```

**观测维度影响**:
| observe_current | 海流观测维度 |
|-----------------|-------------|
| True (默认)     | 3维         |
| False           | 0维         |

---

### 2. 新增 `sonar_mode` 参数与声纳特征提取

**目的**: 将高维声纳网格(225维)压缩为语义特征(20维)，降低观测空间维度，加速RL训练

**背景**:
- 原始15x15声纳网格占观测空间93%
- 高维输入对MLP策略学习困难
- 无障碍时数据稀疏，信息冗余
- 原始实现不包含地形信息

**新增文件**:
- `gym_ocean/envs/components/sonar_feature_extractor.py`

**修改文件**:
- `gym_ocean/config.py`: 添加 `'sonar_mode': 'raw'` 配置项
- `gym_ocean/envs/components/observation_manager.py`: 支持两种声纳模式
- `gym_ocean/envs/components/__init__.py`: 导出新类
- `gym_ocean/envs/auv_env.py`: 传入terrain参数，调用reset方法

---

## Sonar Feature Extractor 详细设计

### 特征结构 (20维)

#### 障碍物特征 (12维)

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | `min_obstacle_distance` | 最近障碍物归一化距离 [0,1] |
| 1 | `min_obstacle_azimuth` | 最近障碍物水平方向 [-1,1] |
| 2 | `min_obstacle_elevation` | 最近障碍物垂直方向 [-1,1] |
| 3-8 | `sector_min_distances[6]` | 6扇区最小距离 (前左/前中/前右/后左/后中/后右) |
| 9 | `near_obstacle_density` | 近距离(<5m)障碍物密度 |
| 10 | `mid_obstacle_density` | 中距离(5-10m)障碍物密度 |
| 11 | `forward_clearance` | 前方中央区域通行空间 |

#### 地形特征 (8维)

| Index | Feature | Description |
|-------|---------|-------------|
| 12 | `seafloor_distance` | 距海底距离 (正=上方, 负=下方) |
| 13 | `surface_distance` | 距海面距离 |
| 14 | `terrain_gradient_forward` | 前进方向地形梯度 |
| 15 | `terrain_gradient_lateral` | 横向地形梯度 |
| 16 | `terrain_roughness` | 局部地形粗糙度 (标准差) |
| 17 | `depth_normalized` | 当前深度归一化 |
| 18 | `altitude_rate` | 高度变化率 (相对海底) |
| 19 | `min_vertical_clearance` | 垂直方向最小间隙 |

### 扇区划分示意图

```
从AUV前方视角:
┌─────────┬─────────┬─────────┐
│ 前左(3) │ 前中(4) │ 前右(5) │  上半部分
├─────────┼─────────┼─────────┤
│ 后左(6) │ 后中(7) │ 后右(8) │  下半部分
└─────────┴─────────┴─────────┘
```

---

## 观测空间维度对比

| Configuration | Sonar Dim | Current Dim | Total Dim | Use Case |
|---------------|-----------|-------------|-----------|----------|
| `sonar_mode='raw'`, `observe_current=True` | 225 | 3 | **242** | CNN策略，需要精细空间信息 |
| `sonar_mode='raw'`, `observe_current=False` | 225 | 0 | **239** | CNN策略，sim-to-real |
| `sonar_mode='features'`, `observe_current=True` | 20 | 3 | **37** | MLP策略，快速训练 |
| `sonar_mode='features'`, `observe_current=False` | 20 | 0 | **34** | MLP策略，sim-to-real |

**最大维度减少**: 242 → 34 (86% reduction)

---

## 观测向量完整结构

### Raw Mode (242维, 默认)

```
[0-8]    AUV状态 (9维): 速度(3) + 姿态(3) + 角速度(3)
[9-11]   海流速度 (3维, 可选)
[12-13]  路径跟踪误差 (2维): 航向误差 + 俯仰角误差
[14-238] 声纳网格 (225维): 15x15 接近度网格
[239-241] 能量观测 (3维, 可选): 功率 + 累计能量 + 能效
```

### Features Mode (37维)

```
[0-8]    AUV状态 (9维): 速度(3) + 姿态(3) + 角速度(3)
[9-11]   海流速度 (3维, 可选)
[12-13]  路径跟踪误差 (2维): 航向误差 + 俯仰角误差
[14-33]  声纳特征 (20维): 障碍物(12) + 地形(8)
[34-36]  能量观测 (3维, 可选): 功率 + 累计能量 + 能效
```

---

## Usage Examples

### 默认配置 (Raw模式)

```python
from gym_ocean import get_default_config, AUVEnv

config = get_default_config()
env = AUVEnv(config=config)
print(env.observation_space.shape)  # (242,)
```

### Features模式 (推荐用于MLP)

```python
config = get_default_config()
config['sonar_mode'] = 'features'
env = AUVEnv(config=config)
print(env.observation_space.shape)  # (37,)
```

### Sim-to-Real配置

```python
config = get_default_config()
config['sonar_mode'] = 'features'
config['observe_current'] = False  # 真实环境无法直接测量海流
env = AUVEnv(config=config)
print(env.observation_space.shape)  # (34,)
```

### 自定义特征提取配置

```python
from gym_ocean.envs.components import SonarFeatureExtractor, SonarFeatureConfig

# 自定义特征提取参数
feature_config = SonarFeatureConfig(
    near_threshold=3.0,      # 近距离阈值 (m)
    mid_threshold=8.0,       # 中距离阈值 (m)
    max_obstacle_distance=20.0,  # 最大障碍物距离
    terrain_sample_radius=5.0,   # 地形采样半径
)

# 手动使用特征提取器
extractor = SonarFeatureExtractor(feature_config)
features = extractor.extract_features(
    sensor_readings=sonar_grid,
    vessel_position=position,
    vessel_attitude=attitude,
    terrain=terrain,
    sonar_range=15.0,
    sensor_span=[120, 40],
    dt=0.1
)
```

---

## API Reference

### Config Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `observe_current` | bool | `True` | 是否观测海流速度 |
| `sonar_mode` | str | `'raw'` | 声纳模式: `'raw'` 或 `'features'` |
| `sonar_range` | float | `15.0` | 声纳最大探测距离 (m) |
| `sensor_span` | list | `[120, 40]` | 传感器扫描范围 [水平角, 垂直角] (度) |
| `sensor_input_size` | list | `[15, 15]` | 声纳网格尺寸 (raw模式) |

### SonarFeatureConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_horizontal_sectors` | int | 6 | 水平扇区数 |
| `n_vertical_sectors` | int | 3 | 垂直扇区数 |
| `near_threshold` | float | 5.0 | 近距离阈值 (m) |
| `mid_threshold` | float | 10.0 | 中距离阈值 (m) |
| `max_obstacle_distance` | float | 30.0 | 障碍物��离归一化上限 |
| `max_terrain_distance` | float | 50.0 | 地形距离归一化上限 |
| `terrain_sample_radius` | float | 10.0 | 地形采样半径 (m) |
| `terrain_sample_points` | int | 8 | 地形采样点数 |

---

## Backward Compatibility

- 默认配置保持不变 (`sonar_mode='raw'`, `observe_current=True`)
- 现有代码无需修改即可正常运行
- `ObservationManager.observe()` 方法新增可选参数 `terrain`，向后兼容

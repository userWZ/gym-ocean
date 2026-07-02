---
title: 配置指南
version: 2.3.0
created: 2025-12-17
updated: 2026-06-27
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 配置指南

## 1. 配置系统概述
Gym-Ocean 使用分层配置系统，允许灵活地管理环境参数。配置实现集中在 `config/_core/` 子目录，通过 `config/__init__.py` 统一导出。

实验场景、算法超参数、CLI 覆盖和 run 级配置快照的管理规范见
`documents/guides/12_experiment_configuration_standard.md`。

配置加载顺序如下：
1. **默认配置 (`gym_ocean/config/defaults.yaml`)**: 包含所有参数的基础值。
2. **任务默认 (`gym_ocean/config/{task}/default.yaml`)**: 特定任务的默认覆盖。
3. **任务内预设配置**: 如 `trainability/easy.yaml`、`robustness/current_rough.yaml`、
   `benchmarks/complex_no_obstacles.yaml`，覆盖任务默认。
4. **运行时覆盖**: 用户在创建环境时传入的参数。

可复用训练环境配置统一维护在 `gym_ocean/config/<task>/` 内。`algorithms/`、
`documents/` 和 run 目录只允许引用环境 preset 或保存快照，不作为环境定义来源。

## 2. 配置文件结构

### 2.1 载具配置 (`vehicle_type`)
```yaml
vehicle_type: ntnu  # 可选: 'ntnu', 'remus100', 'tt_auv', 'bluerov2'
```
- `ntnu`: 轻量级 AUV，适合快速训练（默认使用 RK4 积分器）。
- `remus100`: 高保真模型，模拟更精确。
- `tt_auv`: 鱼雷型 AUV，兼容 TT_OA 项目动力学。
- `bluerov2`: BlueROV2 Heavy 全驱动悬停载具，适合 `hover` 等定点/检查任务。

### 2.2 任务配置 (`task`)
```yaml
task: path_following
```
指定当前环境运行的任务逻辑。可选值：`path_following`, `hover`, `trajectory_tracking`, `docking`, `data_collection`, `terrain_following`, `tidal_nav`。

### 2.3 推力控制 (`thrust_mode`)
```yaml
thrust_mode: manual # 可选: 'auto', 'manual'
```
- `manual`: agent 直接输出 vehicle 声明的完整动作向量。
- `auto`: 仅对 `vehicle.action_spec["auto_channels"]` 中声明的通道使用内置 PI 控制器，其余通道仍由 agent 输出。

不同载具的动作维度不同：

| `vehicle_type` | 动作维度 | 动作语义 |
|---|---:|---|
| `ntnu` / `remus100` / `tt_auv` | 3 | `[thrust, rudder, elevator]` |
| `bluerov2` | 8 | `thruster_1 ... thruster_8` |

### 2.4 传感器配置 (`sonar`)
```yaml
sonar:
  max_range: 25.0
  horizontal_beams: 15
  vertical_beams: 15
  mode: raw  # 'raw' (距离数组) 或 'features' (特征提取)
```

### 2.5 奖励配置 (`rewards`)
```yaml
rewards:
  - tracking
  - obstacle_avoidance
  - energy

reward_weights:
  tracking: 0.6
  obstacle_avoidance: 0.4
```
您可以自由组合奖励组件并调整权重，无需修改代码。

## 3. 如何修改配置

### 3.1 使用统一工厂函数（推荐）
```python
import gym_ocean

# 从 YAML 配置创建，带运行时覆盖
env = gym_ocean.make(
    'terrain_following/default',
    max_steps=5000,
    render_mode='human'
)

# 创建不同任务的环境
env = gym_ocean.make('hover/default')
env = gym_ocean.make('docking/default')
env = gym_ocean.make('trajectory_tracking/default')
env = gym_ocean.make('tidal_nav/default')
```

### 3.2 使用 Config 类
```python
from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv

# 加载配置
config = Config.from_yaml('path_following/default')

# 修改配置
config.max_steps = 5000
config.vehicle_type = 'remus100'

# 创建环境
env = PathFollowingEnv(env_config=config)
```

### 3.3 编程式创建配置
```python
from gym_ocean.config import Config, EnvironsConfig, CurrentConfig, TerrainConfig

config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    max_steps=4000,
    env=EnvironsConfig.create(
        current=CurrentConfig(preset='moderate', enable_waves=True),
        terrain=TerrainConfig(preset='slope', base_depth=-80.0),
    ),
)
env = PathFollowingEnv(env_config=config)
```

对于悬停任务，可以直接切换到全驱动车：

```python
from gym_ocean.config import Config
from gym_ocean.envs import HoverEnv

config = Config(task='hover', vehicle_type='bluerov2', thrust_mode='manual')
env = HoverEnv(env_config=config)
```

### 3.4 使用 YAML 预设文件
项目在 `gym_ocean/config/` 目录下提供了丰富的预设配置：

```
config/
├── _core/                    # 配置实现（不含 YAML）
├── defaults.yaml             # 全局默认
├── data_collection/
├── depth_tracking/
├── path_following/
│   ├── default.yaml
│   ├── matrix.yaml
│   ├── matrix.md
│   ├── trainability/
│   └── robustness/
├── hover/
├── docking/
│   ├── default.yaml
│   └── benchmarks/
├── trajectory_tracking/
├── terrain_following/
│   ├── default.yaml
│   └── benchmarks/
├── tidal_nav/
├── waypoint_nav/
└── target_tracking/
```

可以通过 `gym_ocean.make('任务/分类/预设名')` 直接使用这些预设。
`matrix.yaml` / `matrix.md` 是论文实验矩阵索引，不是 `gym_ocean.make()` 的
scenario 名；训练入口仍使用 Markdown 表格中的 `Scenario` 列。

## 4. 配置组合函数

```python
from gym_ocean.config import compose_config, list_configs, list_tasks

# 列出所有可用配置预设
presets = list_configs()
# ['path_following/trainability/easy', 'terrain_following/benchmarks/complex_no_obstacles', ...]

# 列出所有支持的任务
tasks = list_tasks()
# ['path_following', 'hover', 'docking', ...]

# 手动组合配置（返回原始 dict）
raw = compose_config('terrain_following/default', max_steps=8000)
```

## 5. 环境预设 (Presets)

### 5.1 洋流预设

洋流预设定义在 `environment/current/preset.py` 中：

| 预设 | 说明 |
|------|------|
| `calm` | 静水 / 微弱洋流 |
| `moderate` | 中等洋流 + 可选涡旋 |
| `rough` | 强洋流 + 高湍流 |
| `rough_dynamic` | 强洋流 + 时变 |
| `eddy_rich` | 涡旋密集 |
| `extreme_eddy` | 极端涡旋 |

### 5.2 地形预设

地形预设定义在 `environment/terrain/preset.py` 中：

| 预设 | 说明 |
|------|------|
| `flat` | 平坦海底 |
| `slope` | 斜坡地形 |
| `seamount` | 海底山脉 |
| `canyon` | 海底峡谷 |
| `ridge` | 大洋中脊 |
| `coastal` | 沿岸地形 |
| `complex` | 复杂地形 |
| `rocky` | 岩石地形 |

## 6. 兼容性映射

配置系统内置了旧字段名到新字段名的自动映射：

| 旧字段 | 新字段 | 说明 |
|--------|--------|------|
| `env.ocean` | `env.current` | 洋流配置 |
| `terrain.seafloor_z` | `terrain.base_depth` | 地形深度 |
| `sonar.range` | `sonar.max_range` | 声纳范围 |
| `world` | `env` | 环境配置 |

---
title: 配置指南
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 配置指南

## 1. 配置系统概述
Gym-Ocean 使用分层配置系统，允许灵活地管理环境参数。配置加载顺序如下：
1. **默认配置 (`gym_ocean/config/defaults.yaml`)**: 包含所有参数的基础值。
2. **任务预设**: 特定任务（如 PathFollowing）可能会覆盖部分默认值。
3. **用户覆盖**: 用户在创建环境时传入的 `config_overrides` 字典或 YAML 文件。

## 2. 配置文件结构 (`defaults.yaml`)

主要配置部分如下：

### 2.1 载具配置 (`vehicle_type`)
```yaml
vehicle_type: ntnu  # 可选: 'ntnu', 'remus100', 'tt_auv'
```
- `ntnu`: 轻量级 AUV，适合快速训练。
- `remus100`: 高保真模型，模拟更精确。

### 2.2 任务配置 (`task`)
```yaml
task: path_following
```
指定当前环境运行的任务逻辑。

### 2.3 推力控制 (`thrust_mode`)
```yaml
thrust_mode: manual # 可选: 'auto', 'manual'
```
- `manual`: 动作空间为 3D (surge, pitch, yaw)，直接控制推力。
- `auto`: 动作空间为 2D (speed, heading)，使用内置 PI 控制器转换为推力。

### 2.4 传感器配置 (`sonar`)
```yaml
sonar:
  range: 25.0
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
    'path_following/curriculum/beginner',
    max_steps=5000,
    render_mode='human'
)

# 创建不同任务的环境
env = gym_ocean.make('hover/default')
env = gym_ocean.make('docking/default')
env = gym_ocean.make('trajectory_tracking/default')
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

### 3.3 使用 YAML 预设文件
项目在 `gym_ocean/config/` 目录下提供了丰富的预设配置：

```
config/
├── path_following/
│   ├── default.yaml
│   ├── curriculum/        # 课程学习预设
│   │   ├── beginner.yaml
│   │   ├── intermediate.yaml
│   │   └── expert.yaml
│   └── tests/             # 测试场景
├── hover/
├── docking/
└── trajectory_tracking/
```

可以通过 `gym_ocean.make('任务/分类/预设名')` 直接使用这些预设。

## 4. 预设 (Presets)
项目在 `gym_ocean/config/environs_config.py` 中定义了一些环境预设（如 `current_test`, `obstacle_course`），用于快速切换不同的海洋环境条件（洋流、障碍物密度等）。

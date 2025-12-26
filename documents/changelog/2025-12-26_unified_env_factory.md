---
title: 统一环境创建工厂函数
version: 1.0.0
created: 2025-12-26
updated: 2025-12-26
author: Gym-Ocean Team
status: published
---

# 统一环境创建工厂函数

## 变更概述

添加了 `gym_ocean.make()` 统一工厂函数，作为创建环境的推荐方式。该函数会根据配置自动选择正确的环境类，简化了环境创建流程。

## 变更原因

之前创建环境需要：
1. 手动加载配置：`Config.from_yaml('path_following/default')`
2. 手动选择环境类：`PathFollowingEnv(env_config=config)`

这种方式存在以下问题：
- 用户需要知道配置对应哪个环境类
- 代码冗长，容易出错
- 不同任务需要导入不同的环境类

## 新的推荐用法

```python
import gym_ocean

# 从 YAML 配置创建环境（会自动选择正确的环境类）
env = gym_ocean.make('path_following/curriculum/beginner')
env = gym_ocean.make('hover/default', render_mode='human')
env = gym_ocean.make('docking/default')
env = gym_ocean.make('trajectory_tracking/default')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=1000)

# 从 Config 对象创建
from gym_ocean.config import Config
config = Config.from_yaml('path_following/default')
env = gym_ocean.make(config)
```

## 支持的任务类型

`gym_ocean.make()` 支持以下任务类型（根据配置路径自动推断）：

| 任务 | 配置路径前缀 | 环境类 |
|------|-------------|--------|
| 路径跟踪 | `path_following/` | `PathFollowingEnv` |
| 悬停 | `hover/` | `HoverEnv` |
| 轨迹跟踪 | `trajectory_tracking/` | `TrajectoryTrackingEnv` |
| 对接 | `docking/` | `DockingEnv` |
| 数据采集 | `data_collection/` | `DataCollectionEnv` |
| 地形跟踪 | `terrain_following/` | `TerrainFollowingEnv` |

## API 详情

```python
def gym_ocean.make(config_or_name, render_mode=None, **overrides):
    """
    统一的环境创建工厂函数。
    
    Args:
        config_or_name: 配置名称字符串（如 'path_following/curriculum/beginner'）
                        或 Config 对象
        render_mode: 渲染模式 ('human', 'rgb_array', None)
        **overrides: 配置覆盖参数
    
    Returns:
        对应任务的环境实例
    
    Raises:
        ValueError: 当任务类型未知时
        FileNotFoundError: 当配置文件不存在时
        TypeError: 当 config_or_name 类型不正确时
    """
```

## 其他创建方式（仍然支持）

1. **Gymnasium 标准接口**（无法传入自定义配置）：
   ```python
   import gymnasium as gym
   import gym_ocean
   env = gym.make('Ocean-PathFollowing-v0')
   ```

2. **直接实例化**（需要手动选择环境类）：
   ```python
   from gym_ocean.config import Config
   from gym_ocean.envs import PathFollowingEnv
   config = Config.from_yaml('path_following/default')
   env = PathFollowingEnv(env_config=config)
   ```

## 受影响的文件

### 核心库
- `gym_ocean/__init__.py` - 添加 `make()` 函数和 `_TASK_ENV_MAP`

### Baselines 脚本
- `baselines/train.py` - 使用 `gym_ocean.make()` 替代手动创建
- `baselines/validate_env.py` - 使用 `gym_ocean.make()` 替代手动创建
- `baselines/evaluate.py` - 使用 `gym_ocean.make()` 替代手动创建

### 文档
- `documents/guides/01_user_guide.md` - 更新环境创建示例
- `documents/guides/02_configuration_guide.md` - 更新配置使用方式
- `gym_ocean/config/README.md` - 更新 API 文档
- `baselines/README.md` - 更新环境创建说明

## 迁移指南

### 旧代码
```python
from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv

config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config, render_mode='human')
```

### 新代码
```python
import gym_ocean

env = gym_ocean.make('path_following/curriculum/beginner', render_mode='human')
```

## Baselines 整理

同时整理了 baselines 目录，删除了以下冗余文件：
- `train_v2.py`, `quick_train.py`, `train_terrain_following.py` → 整合到 `train.py`
- `quick_test.py`, `debug_init.py` → 整合到 `validate_env.py`
- `visualize_results.py`, `analyze_results.py` → 整合到 `analyze.py`

最终结构：
```
baselines/
├── train.py            # 统一训练脚本
├── validate_env.py     # 环境验证工具
├── evaluate.py         # 模型评估脚本
├── analyze.py          # 结果分析工具
├── configs/            # 训练配置
├── results/            # 训练结果
└── classical/          # 经典控制器
```


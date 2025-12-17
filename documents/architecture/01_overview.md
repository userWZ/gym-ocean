---
title: gym-ocean 项目总览
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
status: published
---

# gym-ocean 项目总览

gym-ocean 是一个基于 Gymnasium 的水下航行器（AUV）强化学习环境库。

## 核心概念

### 任务环境
- **PathFollowingEnv**: 路径跟踪任务
- **TrajectoryTrackingEnv**: 轨迹跟踪任务（含时间约束）
- **TerrainFollowingEnv**: 地形跟随任务
- **HoverEnv**: 定点悬停任务
- **DockingEnv**: 对接任务
- **DataCollectionEnv**: 数据采集任务

### 模块架构

```mermaid
graph TB
    subgraph 用户接口
        GYM["gymnasium.make()"]
        ENV["TaskEnv 类"]
        CFG["Config YAML"]
    end

    subgraph config 配置系统
        C1["Config"]
        C2["EnvironsConfig"]
        C3["TaskConfig"]
    end

    subgraph environment 环境生成
        E1["TerrainGenerator"]
        E2["OceanGenerator"]
        E3["ObstacleGenerator"]
    end

    subgraph envs 任务环境
        B["BaseAUVEnv"]
        T1["PathFollowingEnv"]
        T2["TrajectoryTrackingEnv"]
        T3["TerrainFollowingEnv"]
        T4["HoverEnv"]
        T5["DockingEnv"]
        T6["DataCollectionEnv"]
        COMP["Components"]
    end

    subgraph vehicles 载具
        V["Vehicle"]
        V1["NTNU AUV"]
        V2["Remus100"]
        V3["TT-AUV"]
    end

    subgraph visualization 可视化
        R1["PyVistaRenderer"]
        R2["MatplotlibRenderer"]
    end

    GYM --> B
    ENV --> B
    CFG --> C1

    C1 --> C2
    C1 --> C3

    C2 --> E1
    C2 --> E2
    C3 --> E3

    B --> T1
    B --> T2
    B --> T3
    B --> T4
    B --> T5
    B --> T6
    B --> COMP
    B --> V
    B --> R1
    B --> R2

    V --> V1
    V --> V2
    V --> V3
```

---

## 快速开始

### 安装

```bash
cd gym_ocean
pip install -e .
```

### 使用方式

**1. Gymnasium 标准接口（推荐）**

```python
import gymnasium as gym

env = gym.make('Ocean-PathFollowing-v0')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

**2. 直接实例化**

```python
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import Config

config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config, render_mode='human')
```

**3. 编程式配置**

```python
from gym_ocean.config import Config, EnvironsConfig, TaskConfig

config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    max_steps=4000,
    world=EnvironsConfig.create(ocean='moderate', terrain='slope'),
    task_config=TaskConfig.for_path_following(
        path_type='random_3d',
        n_waypoints=8,
        obstacles='sparse',
    ),
)

env = PathFollowingEnv(env_config=config)
```

---

## 注册的环境 ID

| 任务 | 环境 ID |
|------|---------|
| 路径跟踪 | `Ocean-PathFollowing-v0` |
| 轨迹跟踪 | `Ocean-TrajectoryTracking-v0` |
| 地形跟随 | `Ocean-TerrainFollowing-v0` |
| 定点悬停 | `Ocean-Hover-v0` |
| 对接任务 | `Ocean-Docking-v0` |
| 数据采集 | `Ocean-DataCollection-v0` |

---

## 目录结构

```
gym_ocean/
├── config/              # 配置系统（YAML + dataclass）
│   ├── path_following/  # 路径跟踪任务预设
│   ├── hover/           # 悬停任务预设
│   └── ...
├── environment/         # 环境生成器
│   ├── terrain/         # 地形生成
│   ├── ocean/           # 洋流模拟
│   └── obstacles/       # 障碍物生成
├── envs/                # 任务环境
│   ├── base_env.py      # 基类
│   ├── path_following/
│   ├── components/      # 共享组件
│   └── wrappers/        # 环境包装器
├── vehicles/            # 载具模型
│   ├── ntnu/
│   ├── remus100/
│   └── tt_auv/
├── visualization/       # 可视化
│   └── renderers/
└── utils/               # 工具函数
```

---

## 相关文档

- [配置系统](02_config.md)
- [环境生成](03_environment.md)
- [任务环境](04_envs.md)
- [载具模块](05_vehicles.md)
- [可视化](06_visualization.md)
- [工具函数](07_utils.md)

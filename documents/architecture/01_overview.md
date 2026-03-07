---
title: gym-ocean 项目总览
version: 3.1.0
created: 2025-12-17
updated: 2026-03-04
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
- **TidalNavEnv**: 潮汐导航任务

### 模块架构

```mermaid
graph TB
    subgraph 用户接口
        GYM["gymnasium.make()"]
        ENV["TaskEnv 类"]
        CFG["Config YAML"]
    end

    subgraph "config 配置系统 (_core/)"
        C1["Config"]
        C2["EnvironsConfig"]
        C3["BaseTaskConfig 及子类"]
        CL["Loader (compose_config)"]
    end

    subgraph "environment 环境生成"
        EG["EnvironsGenerator"]
        E1["TerrainPreset / TerrainGenerator"]
        E2["CurrentPreset / Current"]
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
    CFG --> CL
    CL --> C1

    C1 --> C2
    C1 --> C3

    C2 --> EG
    EG --> E1
    EG --> E2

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

**关键职责划分**：
- `environment/` 负责生成物理世界（地形 + 洋流）
- `envs/components/` 负责任务层元素，按功能分子包：
  - `navigation/` — 运行时导航（LOS 制导、进度追踪）
  - `generation/` — 路径 / 航点 / 轨迹生成
  - `obstacles/` — 障碍物模型与生成
  - `observation/` — ForwardLookingSonar (FLS) 与观测归一化
  - `safety/` — 碰撞检测、终止判定、约束评估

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
from gym_ocean.config import Config, EnvironsConfig

config = Config(
    task='path_following',
    thrust_mode='auto',
    vehicle_type='ntnu',
    max_steps=4000,
    env=EnvironsConfig.create(current='moderate', terrain='slope'),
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
| 潮汐导航 | `Ocean-TidalNav-v0` |

---

## 目录结构

```
gym_ocean/
├── config/              # 配置系统（YAML + dataclass）
│   ├── _core/           # 配置实现
│   │   ├── config.py    # Config, FLSConfig
│   │   ├── environs_config.py  # EnvironsConfig, CurrentConfig, TerrainConfig, BoundsConfig
│   │   ├── task_config.py      # BaseTaskConfig 及各任务子类
│   │   └── loader.py    # YAML 加载与组合
│   ├── path_following/  # 路径跟踪任务预设
│   ├── hover/           # 悬停任务预设
│   ├── residual_rl/     # 残差 RL 预设
│   └── ...
├── environment/         # 物理环境生成
│   ├── current/         # 洋流模拟（多尺度：均流 + 涡旋 + 湍流）
│   │   ├── components/  # MeanCurrent, EddyField, Turbulence
│   │   ├── preset.py    # 洋流预设与工厂
│   │   └── generator.py # 涡旋约束生成
│   └── terrain/         # 地形生成
│       ├── terrain.py   # Terrain 核心模型
│       ├── generator.py # TerrainGenerator (Builder)
│       └── preset.py    # 地形预设与工厂
├── envs/                # 任务环境
│   ├── base_env.py      # BaseAUVEnv 基类
│   ├── path_following/  # PathFollowingEnv (v2: ~14 维观测)
│   ├── trajectory_tracking/  # TrajectoryTrackingEnv (v2: ~24 维观测)
│   ├── terrain_following/    # TerrainFollowingEnv (v2: ~28 维观测)
│   ├── hover/
│   ├── docking/
│   ├── data_collection/
│   ├── tidal_nav/
│   ├── components/      # 共享组件（按功能分子包）
│   │   ├── navigation/          # 运行时导航
│   │   │   ├── path_follower.py          # PathFollower (路径跟踪 LOS)
│   │   │   ├── path_progress_tracker.py  # PathProgressTracker (统一路径进度)
│   │   │   └── trajectory_tracker.py     # TrajectoryTracker (轨迹跟踪 LOS)
│   │   ├── generation/          # 路径/航点/轨迹生成
│   │   │   ├── path_generator.py         # PathGenerator
│   │   │   ├── waypoint_generator.py     # generate_waypoints 等
│   │   │   └── trajectory_generator.py   # Trajectory + generate_trajectory
│   │   ├── obstacles/           # 障碍物
│   │   │   ├── models.py        # Obstacle, MovingObstacle, CapsuleObstacle, CylinderObstacle
│   │   │   └── generator.py     # ObstacleGenerator
│   │   ├── observation/         # 观测构建与传感器
│   │   │   ├── observation_utils.py       # 归一化工具
│   │   │   └── forward_looking_sonar.py   # ForwardLookingSonar, FLSConfig
│   │   ├── safety/              # 安全与终止
│   │   │   ├── collision_detector.py   # CollisionDetector
│   │   │   ├── termination_tracker.py  # TerminationTracker
│   │   │   └── constraint_evaluator.py # ConstraintEvaluator
│   │   ├── auto_thrust_controller.py
│   │   ├── energy_monitor.py
│   │   └── reward_calculator.py
│   └── wrappers/        # 环境包装器（SafeRL, ResidualRL, PINN）
├── vehicles/            # 载具模型
│   ├── ntnu/
│   ├── remus100/
│   └── tt_auv/
├── visualization/       # 可视化
│   └── renderers/
├── pinn/                # PINN 洋流观测器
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

---
title: 用户指南
version: 1.2.0
created: 2025-12-17
updated: 2026-04-09
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 用户指南

## 1. 简介
Gym-Ocean 是一个基于 Gymnasium 的水下航行器（AUV）强化学习环境库。它提供任务环境、海洋物理场、载具动力学和配置系统，旨在促进 AUV 智能控制算法的研究与开发。

从 `v0.4.0` 开始，环境 `info` 返回值已统一升级为标准 schema。新代码应使用：
- `task_name`
- `task`
- `episode`
- `termination`
- `reward_terms`
- `cost_terms`
- `task_metrics`
- `safety_metrics`

## 2. 安装

### 2.1 环境要求
- Python 3.8+
- 操作系统: Linux, macOS, Windows

### 2.2 安装步骤

**开发模式安装（推荐）：**
如果您需要修改代码或运行示例：
```bash
git clone https://github.com/your-repo/gym-ocean.git
cd gym-ocean
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**仅训练依赖：**
```bash
pip install -e ".[training]"
```

**完整开发环境：**
```bash
pip install -e .
pip install -e ".[dev]"
pip install -e ".[training]"
```

## 3. 快速开始

### 3.1 运行基本示例
项目根目录下的 `examples/` 文件夹提供了丰富的示例代码。

**最简单的环境运行：**
```bash
python examples/01_quick_start/basic_usage.py
```

**可视化演示：**
```bash
python examples/03_visualization/render_demo.py
```

### 3.2 创建环境
您可以通过多种方式创建环境。

**方法 1: 统一工厂函数（推荐）**
```python
import gym_ocean

# 从 YAML 配置创建（会自动选择正确的环境类）
env = gym_ocean.make('path_following/curriculum/beginner')
env = gym_ocean.make('hover/default', render_mode='human')

# 带配置覆盖
env = gym_ocean.make('path_following/default', max_steps=1000)

obs, info = env.reset()
```

**方法 2: Gymnasium 标准接口**
```python
import gymnasium as gym
import gym_ocean

env = gym.make('Ocean-PathFollowing-v0')
obs, info = env.reset()
```

**方法 3: 直接实例化**
```python
from gym_ocean.config import Config
from gym_ocean.envs import PathFollowingEnv

config = Config.from_yaml('path_following/default')
env = PathFollowingEnv(env_config=config)
obs, info = env.reset()
```

## 4. 可用环境与任务

Gym-Ocean 目前提供以下核心任务环境：

| 环境 ID | 类名 | 描述 |
| :--- | :--- | :--- |
| `Ocean-PathFollowing-v0` | `PathFollowingEnv` | AUV 需跟随预设的三维路径，保持在管道内并最小化跟踪误差。 |
| `Ocean-Hover-v0` | `HoverEnv` | AUV 需在特定位置保持悬停，抵抗洋流干扰。 |
| `Ocean-TrajectoryTracking-v0` | `TrajectoryTrackingEnv` | AUV 需跟踪随时间变化的参考轨迹。 |
| `Ocean-Docking-v0` | `DockingEnv` | AUV 需导航并对接至水下充电站。 |
| `Ocean-DataCollection-v0` | `DataCollectionEnv` | AUV 需遍历多个目标点进行数据收集。 |
| `Ocean-TerrainFollowing-v0` | `TerrainFollowingEnv` | AUV 需与海底地形保持恒定高度航行。 |
| `Ocean-TidalNav-v0` | `TidalNavEnv` | AUV 在潮汐洋流环境中导航至目标点。 |
| `Ocean-WaypointNav-v0` | `WaypointNavEnv` | AUV 需依次通过多个航点。 |
| `Ocean-DepthTracking-v0` | `DepthTrackingEnv` | AUV 需跟踪给定的深度剖面。 |
| `Ocean-TargetTracking-v0` | `TargetTrackingEnv` | AUV 需持续跟踪动态目标。 |

## 5. 训练与评估

### 5.1 使用 Stable Baselines3 训练
项目提供了基于 Stable Baselines3 的训练脚本。

**训练单个场景：**
```bash
python algorithms/baseline/train.py --scenario path_following/tests/test_path
```

**课程学习训练：**
```bash
python algorithms/baseline/train.py --scenario-group curriculum --curriculum-transfer --use-recommended-timesteps
```

**自定义训练脚本示例：**
```python
from stable_baselines3 import PPO
import gym_ocean

# 使用统一工厂函数创建环境
env = gym_ocean.make('path_following/curriculum/beginner')
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
model.save("ppo_ocean_path_following")
```

### 5.2 验证环境配置
在训练前，可以验证环境配置是否合理：
```bash
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner
```

### 5.3 评估模型
```bash
python algorithms/baseline/evaluate.py --model algorithms/baseline/output/.../best_model.zip --scenario-group curriculum
```

## 6. `info` 使用示例

```python
obs, info = env.reset(seed=42)

action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)

progress = info["task_metrics"]["progress"]
collided = info["safety_metrics"]["collided"]
termination_reason = info["termination"]["reason"]
success = info["episode"]["success"]
reward_breakdown = info["reward_terms"]
```

## 7. 常见问题

**Q: 如何开启渲染？**
A: 在创建环境时指定 `render_mode='human'`：
```python
env = gym.make('Ocean-PathFollowing-v0', render_mode='human')
```

**Q: 如何修改环境配置？**
A: 请参考《配置指南》了解如何通过 YAML 文件或代码覆盖默认配置。

**Q: 升级到 `v0.4.0` 后旧代码报错怎么办？**
A: 旧的 `info["rewards"]`、`info["collision"]`、`info["progress"]` 已移除。请改为读取：
- `info["reward_terms"]`
- `info["safety_metrics"]`
- `info["task_metrics"]["progress"]`

详细迁移说明见 `documents/guides/08_info_contract_migration.md`。

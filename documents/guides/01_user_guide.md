---
title: 用户指南
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: Gym-Ocean Team
status: published
---

# Gym-Ocean 用户指南

## 1. 简介
Gym-Ocean 是一个基于 Gymnasium 的水下航行器（AUV）强化学习环境库。它提供了多种任务场景、逼真的流体动力学模拟以及灵活的配置系统，旨在促进 AUV 智能控制算法的研究与开发。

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
您可以通过 Gymnasium 标准接口或直接实例化类来创建环境。

**方法 1: Gymnasium 注册 ID (推荐)**
```python
import gymnasium as gym
import gym_ocean

env = gym.make('Ocean-PathFollowing-v0')
obs, info = env.reset()
```

**方法 2: 直接实例化**
```python
from gym_ocean.envs import PathFollowingEnv

env = PathFollowingEnv()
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

## 5. 训练与评估

### 5.1 使用 Stable Baselines3 训练
项目提供了基于 Stable Baselines3 的训练脚本。

**快速训练测试：**
```bash
./baselines/quick_train.sh
```

**自定义训练脚本示例：**
```python
from stable_baselines3 import PPO
import gym_ocean
import gymnasium as gym

env = gym.make('Ocean-PathFollowing-v0')
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
model.save("ppo_ocean_path_following")
```

### 5.2 评估模型
```bash
python baselines/evaluate_scenarios.py --model-path ppo_ocean_path_following.zip --env-id Ocean-PathFollowing-v0
```

## 6. 常见问题

**Q: 如何开启渲染？**
A: 在创建环境时指定 `render_mode='human'`：
```python
env = gym.make('Ocean-PathFollowing-v0', render_mode='human')
```

**Q: 如何修改环境配置？**
A: 请参考《配置指南》了解如何通过 YAML 文件或代码覆盖默认配置。

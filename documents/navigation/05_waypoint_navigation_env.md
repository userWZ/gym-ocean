---
title: Waypoint Navigation 环境说明
version: 1.0.0
created: 2026-03-02
updated: 2026-03-02
author: Gym-Ocean Team
status: published
---

# Waypoint Navigation 环境说明

`WaypointNavigationEnv` 用于“逐个 waypoint 导航”任务，不依赖连续路径横向误差作为成功标准。

## 1. 设计动机

- 目标是验证智能体在低净空地形中的安全导航能力。
- 相比 PathFollowing/TerrainFollowing，该任务弱化“沿预设曲线行驶”的先验，避免路径本身掩盖 SafeRL 约束收益。
- 成功条件是按顺序通过全部航点（由 `WaypointManager` 管理）。

## 2. 环境入口

- Gymnasium ID：`Ocean-WaypointNavigation-v0`
- 配置入口：`waypoint_navigation/default`
- SafeRL 低净空配置：`waypoint_navigation/safe_rl/low_clearance`

示例：

```python
import gym_ocean

env = gym_ocean.make("waypoint_navigation/default")
obs, info = env.reset(seed=42)
```

## 3. 观测设计

观测由以下部分拼接并归一化到 `[-1, 1]`：

- 载具状态（姿态/速度相关基础状态）
- 海流观测（可选）
- 相对当前航点的航向误差、俯仰误差
- 前向地形剖面（10 点）
- 局部与前向地形梯度（2 维）
- 净空误差（相对目标净空）
- 当前净空

这样既保留了 waypoint 任务目标，也保留低净空安全评估所需的地形上下文。

## 4. 奖励结构

总奖励为加权和：

- `tracking`：当前航点距离惩罚 + 航向/俯仰误差惩罚 + 进度增量奖励
- `clearance`：围绕目标净空的非对称势能场（高于目标缓慢衰减，低于目标快速惩罚）
- `waypoint_bonus`：通过航点即时奖励，最终完成额外奖励
- `roll_stability`：横滚与偏航角速度稳定惩罚
- `collision`：碰撞即时惩罚

默认权重见配置：

- `gym_ocean/config/waypoint_navigation/default.yaml`
- `gym_ocean/config/waypoint_navigation/safe_rl/low_clearance.yaml`

## 5. 终止与截断

`terminated=True`：

- 仅当全部航点按顺序通过（`reached_goal=True`）。

`truncated=True`：

- 超过最大步数、累计奖励低于阈值、姿态超限
- 长时间偏离当前航点过大
- 连续碰撞次数超限

## 6. 与 TerrainFollowing 的关键差异

- TerrainFollowing 以“沿平滑路径持续跟随”为主；
- WaypointNavigation 以“逐点通过序列目标”为主；
- 两者都支持净空安全观测与 SafeRL 成本约束，但前者更依赖路径先验，后者更接近离散导航决策。

## 7. 验证脚本

仓库提供快速验证脚本：

```bash
python baselines/validate_waypoint_environment.py
```

该脚本检查：

- `gym_ocean.make("waypoint_navigation/default")` 可正常 reset/step
- `gym.make("Ocean-WaypointNavigation-v0")` 注册可用
- `SafeRLWrapper` 下可输出 `cost`
